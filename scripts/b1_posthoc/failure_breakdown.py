"""B1 post-hoc analysis, done AFTER the results were seen; not part of docs/b1_immediate_fixed_plan.md, no test.

    python scripts/b1_posthoc/failure_breakdown.py results/b1_immediate_fixed

Lives outside scripts/b1/ on purpose: the B1 lock hashes scripts/b1/*.py, and a new file there would make
scripts/b1/analyze_b1.py refuse the run.

1. Where failed requests come from (one worker, events are sequential). A busy period is a run of events with no
   idle gap (next start within 0.05 s of the previous model_ready). A request fails if it is late or its batch round
   went over the pooled budget.
2. End-of-chain calibration F1. Every arm deletes the same rows and training is deterministic, so an arm's final F1
   in a block is a function of shard_rounds alone; count touched shards ending at 20 rounds, and how much of the
   immediate_fixed -> immediate F1 gap each arm recovers.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ARMS = ['dt_queue', 'edf', 'immediate', 'immediate_fixed']
CATEGORIES = ['full_batch', 'fixed_late_after_full', 'fixed_late_no_full', 'fixed_over_budget_only']
IDLE_GAP = 0.05


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def classify(ev):
    """Failure category per request, plus Full-batch counts."""
    out, full = Counter(), Counter()
    full_in_period, last_ready = False, None
    for e in ev:
        if last_ready is None or e['started_seconds']-last_ready > IDLE_GAP:
            full_in_period = False
        over, is_full = e['round_over_budget'], e['policy'] == 'shard_full'
        if is_full:
            full['batches'] += 1
            full['batches_all_ok'] += not over and all(x == 0 for x in e['lateness_seconds'])
            full['over_budget'] += over
        for lateness in e['lateness_seconds']:
            late = lateness > 0
            if not late and not over:
                out['ok'] += 1
            elif is_full:
                out['full_batch'] += 1
            elif late:
                out['fixed_late_after_full' if full_in_period else 'fixed_late_no_full'] += 1
            else:
                out['fixed_over_budget_only'] += 1
        full_in_period |= is_full
        last_ready = e['model_ready_seconds']
    return out, full


def main(root):
    rows, fails, fulls = [], [], []
    for block in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith('r')):
        run = json.loads((block/'run.json').read_text())
        for arm in ARMS:
            ev = events(block/arm/'events.jsonl')
            out, full = classify(ev)
            fails.append(dict(arm=arm, environment=run['environment'], **out))
            fulls.append(dict(arm=arm, environment=run['environment'], **full))
            final = json.loads((block/arm/'final.json').read_text())
            touched = {e['shard'] for e in ev}
            rows.append(dict(block=block.name, family=run['family'], arm=arm,
                             f1=final['summary']['calibration_macro_f1'], touched=len(touched),
                             touched20=sum(final['shard_rounds'][str(s)] == 20 for s in touched),
                             rounds=tuple(sorted(final['shard_rounds'].items()))))
    fails = pd.DataFrame(fails).fillna(0)
    for c in ['ok', *CATEGORIES]:
        fails[c] = fails.get(c, 0)
    pd.set_option('display.width', 200)
    print('# 1. Failed requests by cause (all blocks)')
    t = fails.groupby('arm')[['ok', *CATEGORIES]].sum().astype(int)
    t['failed'] = t[CATEGORIES].sum(axis=1)
    print(t.to_string())
    print('\n# 1b. By environment')
    print(fails.groupby(['environment', 'arm'])[['ok', *CATEGORIES]].sum().astype(int).to_string())
    print('\n# 1c. Full batches')
    print(pd.DataFrame(fulls).fillna(0).groupby('arm')[['batches', 'batches_all_ok', 'over_budget']].sum()
          .astype(int).to_string())

    df = pd.DataFrame(rows)
    f1 = df.pivot(index='block', columns='arm', values='f1')
    gap = f1['immediate']-f1['immediate_fixed']
    print('\n# 2. End-of-chain F1')
    s = df.groupby('arm')[['touched', 'touched20']].sum()
    s['share20'] = (s.touched20/s.touched).round(3)
    m = df.groupby('arm').f1.mean()
    s['mean_f1'] = m.round(4)
    s['gap_recovered_ratio_of_means'] = ((m-m['immediate_fixed'])/(m['immediate']-m['immediate_fixed'])).round(3)
    print(s.to_string())
    print('\ntouched shards at 20 per block, by family')
    print(df[df.arm.isin(['edf', 'dt_queue'])].groupby(['arm', 'family'])[['touched', 'touched20']].mean()
          .round(2).to_string())
    rounds = df.pivot(index='block', columns='arm', values='rounds')
    for arm in ['edf', 'dt_queue']:
        same = (rounds[arm] == rounds['immediate_fixed'])
        equal_f1 = (f1[arm] == f1['immediate_fixed'])
        print(f'\n{arm}: blocks ending with the same shard_rounds as immediate_fixed: {int(same.sum())}/81; '
              f'same rounds but different F1: {int((same & ~equal_f1).sum())}')
        d = df[df.arm == arm].set_index('block')
        rec = ((d.f1-f1['immediate_fixed'])/gap).rename('recovered')
        print(pd.concat([d.touched20, rec], axis=1).groupby('touched20').recovered.agg(['mean', 'count'])
              .round(3).to_string())


if __name__ == '__main__':
    main(Path(sys.argv[1]))

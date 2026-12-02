"""Audit and the predeclared analysis of B1 (docs/b1_immediate_fixed_plan.md).

    python scripts/b1/analyze_b1.py results/b1_immediate_fixed
    python scripts/b1/analyze_b1.py runs/b1_smoke --smoke

Reads only the run directory (no training). Unit of analysis: the block. Reference arm R = cfg['b1']['reference']
(immediate_fixed); comparators X = cfg['b1']['comparators'] (edf, dt_queue).
- B1-J: d = X - R in joint-success requests per block; two-sided Wilcoxon signed-rank, Holm over the comparators.
  Verdict 'X higher' / 'R higher' when Holm p < alpha, otherwise 'not detected'.
- B1-Q: the same on calibration macro-F1 of the final model, Holm over the comparators.
- Descriptive (no test): calibration FPR differences, per-arm table, the outcome of every request (joint success, late
  only, over budget only, both), J differences by family, load and environment, and the pairs of
  cfg['b1']['descriptive_pairs'] for comparison with C1/C2 (other seeds, other run).
Every mean difference has a 95 % percentile bootstrap interval over blocks.
Writes report.md, tests.json, paired.csv and outcomes.csv into the run directory.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from scripts.b1.run_b1 import source_hashes
from scripts.dt.analyze_orchestration import audit_arm, bootstrap_ci, holm, wilcoxon

KEYS = ('family', 'load', 'environment')
OUTCOMES = ('joint', 'late_only', 'budget_only', 'both')


def outcomes(directory):
    """Per request of one arm: 'joint' (on time and its batch within the pooled round budget), 'late_only',
    'budget_only' (on time, batch over budget) or 'both'."""
    counts = dict.fromkeys(OUTCOMES, 0)
    for line in (directory/'events.jsonl').read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        over = bool(e['round_over_budget'])
        for t in e['lateness_seconds']:
            late = t > 0
            counts['both' if late and over else 'late_only' if late else 'budget_only' if over else 'joint'] += 1
    return counts


def load(root, smoke=False):
    lock = json.loads((root/'protocol_lock.json').read_text(encoding='utf-8'))
    cfg = lock['config']
    if smoke and not cfg['purpose'].startswith('SMOKE ONLY'):
        raise ValueError('--smoke is only for runs of the smoke config')
    if 'b1' not in cfg or not any(p.startswith('scripts/b1/') for p in lock['source_sha256_lf']):
        raise ValueError('not a B1 run: start it with scripts/b1/run_b1.py')
    config_path = next(ROOT/p for p in lock['source_sha256_lf'] if p.startswith('configs/'))
    plan_path = next(ROOT/p for p in lock['source_sha256_lf'] if p.startswith('docs/'))
    current = source_hashes(config_path, plan_path)
    changed = sorted(p for p, h in lock['source_sha256_lf'].items() if current.get(p) != h)
    if changed and not smoke:
        raise ValueError(f'code/config changed after the freeze: {changed}')
    rows, outcome_rows = [], []
    for block in sorted(p for p in root.iterdir() if (p/'complete.json').exists()):
        run = json.loads((block/'run.json').read_text(encoding='utf-8'))
        summaries = json.loads((block/'complete.json').read_text(encoding='utf-8'))['summaries']
        if sorted(s['predictor'] for s in summaries) != sorted(cfg['arms']):
            raise ValueError(f'{block}: arms differ from the config')
        for s in summaries:
            arm = block/s['predictor']
            joint = audit_arm(arm, run['requests'])
            counts = outcomes(arm)
            if counts['joint'] != joint or sum(counts.values()) != len(run['requests']):
                raise ValueError(f'{arm}: outcome counts disagree with the audit')
            outcome_rows.append(dict(block=s['block'], predictor=s['predictor'], **{k: s[k] for k in KEYS}, **counts))
        rows.extend(summaries)
    if not rows:
        raise ValueError(f'{root}: no complete block')
    return cfg, changed, pd.DataFrame(rows), pd.DataFrame(outcome_rows)


def describe(d, a):
    d = np.asarray(d, float)
    return dict(mean_delta=float(d.mean()), sd=float(d.std(ddof=1)) if len(d) > 1 else None,
                ci95=bootstrap_ci(d, a['bootstrap_resamples'], a['bootstrap_seed']),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()))


def tested(wide, reference, comparators, a):
    """Two-sided Wilcoxon of comparator - reference per block, Holm over the comparators."""
    ps = [wilcoxon((wide[x]-wide[reference]).to_numpy(), 'two-sided') for x in comparators]
    out = {}
    for x, p, p_holm in zip(comparators, ps, holm(ps)):
        row = dict(describe((wide[x]-wide[reference]).to_numpy(), a), p=p, p_holm=p_holm)
        significant = p_holm < a['alpha']
        row['verdict'] = (f'{x} higher' if significant and row['mean_delta'] > 0 else
                          f'{reference} higher' if significant and row['mean_delta'] < 0 else 'not detected')
        out[x] = row
    return out


def by_group(delta, meta):
    return {k: {f'{g:g}' if isinstance(g, float) else str(g): float(v)
                for g, v in delta.groupby(meta[k]).mean().items()} for k in KEYS}


def analyze(root, smoke=False):
    cfg, changed, frame, outcome_frame = load(root, smoke)
    a, b1 = cfg['analysis'], cfg['b1']
    ref, comparators = b1['reference'], b1['comparators']
    meta = frame.drop_duplicates('block').set_index('block')[list(KEYS)]
    wide = {m: frame.pivot(index='block', columns='predictor', values=m)
            for m in ('joint_success_requests', 'calibration_macro_f1', 'calibration_fpr')}
    expected = len(cfg['seeds'])*len(cfg['families'])*len(cfg['loads'])*len(cfg['environments'])
    blocks = frame['block'].nunique()
    tests = dict(blocks=blocks, expected_blocks=expected, complete=blocks == expected,
                 all_exact=bool(frame['bit_exact'].all() and frame['exact_all_events'].all()),
                 smoke=smoke, sources_changed_since_lock=changed, reference=ref)
    tests['b1_j'] = tested(wide['joint_success_requests'], ref, comparators, a)
    tests['b1_q_f1'] = tested(wide['calibration_macro_f1'], ref, comparators, a)
    tests['fpr'] = {x: describe((wide['calibration_fpr'][x]-wide['calibration_fpr'][ref]).to_numpy(), a)
                    for x in comparators}
    pairs = [(x, ref) for x in comparators] + [tuple(p) for p in b1['descriptive_pairs']]
    tests['j_by_group'] = {f'{x} - {y}': by_group(wide['joint_success_requests'][x]-wide['joint_success_requests'][y],
                                                  meta) for x, y in pairs}
    tests['descriptive_pairs'] = {
        f'{x} - {y}': dict(j=describe((wide['joint_success_requests'][x]-wide['joint_success_requests'][y]).to_numpy(), a),
                           f1=describe((wide['calibration_macro_f1'][x]-wide['calibration_macro_f1'][y]).to_numpy(), a))
        for x, y in map(tuple, b1['descriptive_pairs'])}

    per_arm = frame.groupby('predictor').agg(
        requests=('requests', 'sum'), joint_success=('joint_success_requests', 'sum'),
        deadline_misses=('deadline_misses', 'sum'), service_seconds=('service_seconds', 'sum'),
        latency_p95_mean=('latency_p95_seconds', 'mean'), full_requests=('full_requests', 'sum'),
        calibration_f1=('calibration_macro_f1', 'mean'), calibration_fpr=('calibration_fpr', 'mean'))
    per_arm = per_arm.join(outcome_frame.groupby('predictor')[list(OUTCOMES)].sum()).reindex(cfg['arms'])
    per_arm['joint_success_rate'] = per_arm['joint_success']/per_arm['requests']
    over = outcome_frame.assign(over_budget=outcome_frame['budget_only']+outcome_frame['both'])
    over_by_env = over.pivot_table(index='predictor', columns='environment', values='over_budget', aggfunc='sum')
    over_by_env = over_by_env.reindex(index=cfg['arms'], columns=cfg['environments'], fill_value=0)
    tests['over_budget_requests_by_environment'] = {k: {e: int(v) for e, v in r.items()}
                                                    for k, r in over_by_env.iterrows()}

    paired_rows = []
    for x, y in pairs:
        for metric, w in wide.items():
            for block, d in (w[x]-w[y]).items():
                paired_rows.append(dict(block=block, **meta.loc[block].to_dict(), comparison=f'{x} - {y}',
                                        metric=metric, delta=float(d)))
    pd.DataFrame(paired_rows).to_csv(root/'paired.csv', index=False)
    outcome_frame.to_csv(root/'outcomes.csv', index=False)
    (root/'tests.json').write_text(json.dumps(tests, indent=2), encoding='utf-8')
    (root/'report.md').write_text(report(cfg, tests, per_arm, over_by_env), encoding='utf-8')
    return tests, per_arm


def ci(r, digits):
    return f"[{r['ci95'][0]:+.{digits}f}; {r['ci95'][1]:+.{digits}f}]"


def report(cfg, tests, per_arm, over_by_env):
    ref = tests['reference']
    lines = [f"# B1: `{ref}` vs `{'`, `'.join(cfg['b1']['comparators'])}`", '',
             f"Blocks {tests['blocks']}/{tests['expected_blocks']}; every chain exact: {tests['all_exact']}; "
             f"smoke: {tests['smoke']}; sources changed since lock: {tests['sources_changed_since_lock'] or 'none'}.", '',
             '## Per arm', '',
             '| Arm | Joint success | Rate | Late only | Over budget only | Both | Service (s) | Latency p95 mean (s) '
             '| Full requests | F1 cal. | FPR cal. |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in per_arm.iterrows():
        lines.append(f"| `{name}` | {int(r.joint_success)}/{int(r.requests)} | {r.joint_success_rate:.3f} | "
                     f"{int(r.late_only)} | {int(r.budget_only)} | {int(r.both)} | {r.service_seconds:.1f} | "
                     f"{r.latency_p95_mean:.2f} | {int(r.full_requests)} | {r.calibration_f1:.4f} | "
                     f"{r.calibration_fpr:.4f} |")
    for title, key, digits in ((f'B1-J: joint success per block, X - `{ref}` (two-sided Wilcoxon, Holm)', 'b1_j', 2),
                               (f'B1-Q: calibration macro-F1, X - `{ref}` (two-sided Wilcoxon, Holm)', 'b1_q_f1', 4)):
        lines += ['', f'## {title}', '', '| X | Mean Δ | CI 95 % | SD | W/T/L | p | p Holm | Verdict |',
                  '|---|---:|---|---:|---|---:|---:|---|']
        for x, r in tests[key].items():
            sd = 'n/a' if r['sd'] is None else f"{r['sd']:.{digits}f}"
            lines.append(f"| `{x}` | {r['mean_delta']:+.{digits}f} | {ci(r, digits)} | {sd} | "
                         f"{r['wins']}/{r['ties']}/{r['losses']} | {r['p']:.4f} | {r['p_holm']:.4f} | {r['verdict']} |")
    lines += ['', f'## Descriptive: calibration FPR, X - `{ref}`', '', '| X | Mean Δ | CI 95 % |', '|---|---:|---|']
    for x, r in tests['fpr'].items():
        lines.append(f"| `{x}` | {r['mean_delta']:+.4f} | {ci(r, 4)} |")
    lines += ['', '## Descriptive: J difference by family, load and environment', '']
    for key in KEYS:
        groups = list(next(iter(tests['j_by_group'].values()))[key])
        lines += [f'| Pair \\ {key} | ' + ' | '.join(groups) + ' |', '|---|' + '---:|'*len(groups)]
        for pair, g in tests['j_by_group'].items():
            lines.append(f'| `{pair}` | ' + ' | '.join(f'{g[key][k]:+.2f}' for k in groups) + ' |')
        lines.append('')
    lines += ['## Descriptive: requests whose batch went over the pooled budget, by environment', '',
              '| Arm | ' + ' | '.join(over_by_env.columns) + ' |', '|---|' + '---:|'*len(over_by_env.columns)]
    for name, r in over_by_env.iterrows():
        lines.append(f'| `{name}` | ' + ' | '.join(str(int(v)) for v in r) + ' |')
    lines += ['', '## Descriptive: pairs to compare with C1/C2 (new seeds, new run)', '',
              '| Pair | Mean Δ J | CI 95 % | W/T/L | Mean Δ F1 | CI 95 % |', '|---|---:|---|---|---:|---|']
    for pair, r in tests['descriptive_pairs'].items():
        j, f = r['j'], r['f1']
        lines.append(f"| `{pair}` | {j['mean_delta']:+.2f} | {ci(j, 2)} | {j['wins']}/{j['ties']}/{j['losses']} | "
                     f"{f['mean_delta']:+.4f} | {ci(f, 4)} |")
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path)
    parser.add_argument('--smoke', action='store_true',
                        help='smoke runs only: report source changes since the lock instead of refusing')
    args = parser.parse_args(argv)
    tests, per_arm = analyze(args.root, smoke=args.smoke)
    print(per_arm.to_string())
    print(json.dumps({k: tests[k] for k in ('blocks', 'expected_blocks', 'complete', 'all_exact')}, indent=2))
    for key in ('b1_j', 'b1_q_f1'):
        for x, r in tests[key].items():
            print(f"{key}: {x} - {tests['reference']}: {r['mean_delta']:+.4f} {r['ci95']} p_holm={r['p_holm']:.4f} "
                  f"-> {r['verdict']}")


if __name__ == '__main__':
    main()

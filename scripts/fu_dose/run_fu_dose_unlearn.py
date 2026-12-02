"""Unlearning rows for the dose-response conditions of scripts/fu_dose/run_fu_dose.py: for every deletion condition,
the original model, the retrain from scratch on D \\ F, and the two exact unlearning policies of the sharded unlearner,
in the layout of the FU table.

    python scripts/fu_dose/run_fu_dose_unlearn.py results/fu_dose/unlearn --jobs 5
    python scripts/fu_dose/run_fu_dose_unlearn.py results/fu_dose/unlearn --summarize

- `retrain`: every shard from a fresh initialisation (its seed) for R_base rounds on the rows still alive;
- `shard_full`: the shards that hold a deleted row are retrained as in `retrain`; the other shards are the original's.
  It equals `retrain` bit for bit iff the untouched shards of the original equal their retrain (checked);
- `shard_fixed`: the touched shards are retrained from a fresh initialisation for shard_fixed_rounds (10) only.
Cost = rows x rounds of the training each model needs, relative to `retrain` (wall time is not measured: seeds run in
parallel). Utility on calibration, threshold re-chosen on validation (Youden); the test split is not loaded.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from scripts.fu_dose.run_fu_dose import CLIENTS, FRACTIONS, CLIENT_COUNTS, MIN_CAL_ROWS, RULE, SHARDS, conditions, load

MODELS = ('original', 'retrain', 'shard_full', 'shard_fixed')


def fresh(base, alive, j, rounds):
    from src.fu.shard_exact import _Trainer
    idx = base._shard_idx(base.assignment, j) if alive is None else np.sort(np.concatenate(
        [base.parts[c][alive[base.parts[c]]] for c in base.assignment[j]]))
    if not len(idx):
        return None, 0
    trn = _Trainer(base, j, idx, base.seed + 1000*j)
    for _ in range(rounds):
        trn.step(None, None)
    return trn.entry(), int(len(idx))*rounds


def ensemble(base, shards, alive):
    fed = base.fork('shard_full')
    fed.alive, fed.shards, fed.pending = alive.copy(), list(shards), []
    return fed


def same_bits(a, b):
    import torch
    if (a is None) != (b is None):
        return False
    return a is None or all(torch.equal(x, y) for x, y in zip(a.model.state_dict().values(), b.model.state_dict().values()))


def run_seed(args):
    seed, out_dir = args
    import torch
    from scipy.special import expit
    from scripts.fu_table.run_fu_table import quality, threshold
    from scripts.shard.train_config import CONFIGS
    from src.fu.shard_exact import ShardConfig, ShardedUnlearner, assign_shards
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data, _, types, parts = load()
    config = ShardConfig.from_train_config(CONFIGS['standard'], min_clients_design=4, merge_below=3)
    base = ShardedUnlearner(data['train'], data['validation'], parts, assign_shards(SHARDS, CLIENTS), seed, 'shard_full', config)
    rb, rf = base.r_base, config.shard_fixed_rounds
    owner_shard = np.empty(CLIENTS, int)
    for j, a in enumerate(base.assignment_initial):
        owner_shard[a] = j
    shard_of_row = owner_shard[base.owner]
    n = len(data['train']['y'])
    full_alive = np.ones(n, bool)
    original = [fresh(base, full_alive, j, rb)[0] for j in range(SHARDS)]
    cal, val = data['calibration'], data['validation']
    rows, per_type = [], []
    for name, (kind, dose, forget) in conditions(seed, data, types, parts).items():
        if kind == 'noise':
            continue
        alive = full_alive.copy()
        alive[forget] = False
        touched = sorted(set(shard_of_row[forget].tolist()))
        retrain_parts = [fresh(base, alive, j, rb) for j in range(SHARDS)]
        fixed_parts = {j: fresh(base, alive, j, rf) for j in touched}
        shards = {'original': original,
                  'retrain': [s for s, _ in retrain_parts],
                  'shard_full': [retrain_parts[j][0] if j in touched else original[j] for j in range(SHARDS)],
                  'shard_fixed': [fixed_parts[j][0] if j in touched else original[j] for j in range(SHARDS)]}
        cost = {'original': 0, 'retrain': sum(c for _, c in retrain_parts),
                'shard_full': sum(retrain_parts[j][1] for j in touched), 'shard_fixed': sum(fixed_parts[j][1] for j in touched)}
        models = {m: ensemble(base, shards[m], full_alive if m == 'original' else alive) for m in MODELS}
        views = {}
        for m, fed in models.items():
            t = threshold(fed, RULE)
            views[m] = dict(t=t, mc=fed.margin(cal['X']), mv=fed.margin(val['X']), mf=fed.margin(data['train']['X'][forget]))
        r = views['retrain']
        for m in MODELS:
            v = views[m]
            q = quality(cal['y'], v['mc'], v['t'])
            rows.append(dict(seed=seed, condition=name, kind=kind, dose=dose, model=m, deleted_pct=100*len(forget)/n,
                             shards_touched=len(touched),
                             bit_exact_vs_retrain=all(same_bits(a, b) for a, b in zip(shards[m], shards['retrain'])),
                             agree_retrain_cal=float(np.mean((v['mc'] >= v['t']) == (r['mc'] >= r['t']))),
                             mae_prob_forget_vs_retrain=float(np.abs(expit(v['mf'])-expit(r['mf'])).mean()),
                             flagged_forget=float(np.mean(v['mf'] >= v['t'])),
                             cost_rows_x_rounds=cost[m], cost_vs_retrain=cost[m]/cost['retrain'], threshold=v['t'], **q))
            if kind == 'type':
                for split, mm in (('calibration', v['mc']), ('validation', v['mv'])):
                    mask = types[split] == dose
                    per_type.append(dict(seed=seed, condition=name, model=m, split=split, type=dose, rows=int(mask.sum()),
                                         recall=float(np.mean(mm[mask] >= v['t']))))
        print(json.dumps(dict(seed=seed, condition=name, full_bit_exact=rows[-2]['bit_exact_vs_retrain'],
                              f1={m: round(x['macro_f1'], 4) for m, x in zip(MODELS, rows[-4:])})), flush=True)
    d = Path(out_dir)/f'seed_{seed}'
    d.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(d/'models.csv', index=False)
    pd.DataFrame(per_type).to_csv(d/'types.csv', index=False)
    (d/'complete.json').write_text(json.dumps(dict(seed=seed, ended_local=time.strftime('%Y-%m-%dT%H:%M:%S'))), encoding='utf-8')
    return seed


def summarize(out):
    m = pd.concat([pd.read_csv(f) for f in sorted(out.glob('seed_*/models.csv'))], ignore_index=True)
    t = pd.concat([pd.read_csv(f) for f in sorted(out.glob('seed_*/types.csv'))], ignore_index=True)
    m.to_csv(out/'models_all.csv', index=False)
    t.to_csv(out/'types_all.csv', index=False)
    g = m.groupby(['condition', 'model']).agg(
        deleted_pct=('deleted_pct', 'mean'), shards_touched=('shards_touched', 'mean'), bit=('bit_exact_vs_retrain', 'mean'),
        agree=('agree_retrain_cal', 'mean'), mae_f=('mae_prob_forget_vs_retrain', 'mean'), macro_f1=('macro_f1', 'mean'),
        fpr=('fpr', 'mean'), recall=('recall_attack', 'mean'), roc_auc=('roc_auc', 'mean'), cost=('cost_vs_retrain', 'mean'),
        seeds=('seed', 'nunique')).reset_index()
    g.to_csv(out/'summary.csv', index=False)
    cal_rows = t[t.split == 'calibration'].groupby('type').rows.first()
    tt = t[t.split == t.type.map(lambda x: 'calibration' if cal_rows.get(x, 0) >= MIN_CAL_ROWS else 'validation')]
    tt.groupby(['condition', 'model']).recall.mean().reset_index().to_csv(out/'type_recall.csv', index=False)
    print(f'wrote {out/"summary.csv"}; seeds {sorted(m.seed.unique())}; shard_full bit-exact share '
          f'{m[m.model == "shard_full"].bit_exact_vs_retrain.mean():.3f}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='*', default=[77042, 77043, 77044, 77045, 77046])
    parser.add_argument('--jobs', type=int, default=5)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args(argv)
    if not args.summarize:
        args.output.mkdir(parents=True, exist_ok=True)
        todo = [s for s in args.seeds if not (args.output/f'seed_{s}'/'complete.json').exists()]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for seed in pool.map(run_seed, [(s, str(args.output)) for s in todo]):
                print(json.dumps(dict(seed=seed, status='complete')), flush=True)
    summarize(args.output)


if __name__ == '__main__':
    main()

"""Threshold-free metrics added to the FU table (results/fu_table) after its run, on 2026-11-29: average precision with
attack and with normal as the positive class, FPR at attack recall 0.95 / 0.99, and the class shares (the AP baselines).

    python scripts/fu_table_ap/run_fu_table_ap.py results/fu_table results/fu_table_ap [--only r0_proportional]

The FU-table run saved metrics and weight hashes, not margins. Every final model is therefore rebuilt with the same code,
config, seeds and stream, and used only if (a) its weights hash equals the one in models.csv and (b) its threshold and
every stored metric are reproduced; otherwise the script stops. Final states:
- original: fit;
- retrain: a fresh ensemble fit on D \\ F (all requests of the unit). shard_full equals it bit for bit (checked by the
  run, and here by its stored hash), so it is not replayed;
- shard_fixed: the requests replayed one by one with unlearn_batch(..., 'shard_fixed'), as in the run;
- original_single, retrain_single: as in the run.
Nothing is timed and nothing in the locked run directory is written. Not part of the protocol (docs/fu_table_plan.md):
descriptive, on the splits the run already evaluated; nothing is tuned on it. Bootstrap as make_fu_table.py.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from scripts.dt.machine import prefer_performance
from scripts.dt.run_batch_dt import weights_sha
from scripts.dt.run_online_confirmation import stream_config, write_json
from scripts.dt.run_predictive_confirmation import keep_awake
from scripts.dt.run_stress_trajectories import stream_requests
from scripts.fu_table.make_fu_table import boot_mean
from scripts.fu_table.run_fu_table import eval_splits, fresh_ensemble, load_data, quality, threshold
from scripts.shard.fpr_threshold_check import fpr_at_recall, sweep
from scripts.shard.shard_v2 import data_content_sha256
from scripts.shard.shard_v3 import EXPECTED_CLIENT_ROWS
from scripts.shard.train_config import CONFIGS
from src.data.federated import partition
from src.fu.shard_exact import ForgetRequest, ShardConfig, ShardedUnlearner, assign_shards

ORDER = ['original', 'retrain', 'shard_full', 'shard_fixed', 'original_single', 'retrain_single']
REFERENCE = {'original': 'retrain', 'shard_full': 'retrain', 'shard_fixed': 'retrain', 'original_single': 'retrain_single'}
CHECKED = ('threshold', 'macro_f1', 'fpr', 'recall_attack', 'roc_auc', 'macro_f1_default_threshold',
           'fpr_default_threshold', 'recall_attack_default_threshold')
NEW = ('ap_attack', 'ap_normal', 'fpr_at_recall_95', 'fpr_at_recall_99', 'share_attack', 'share_normal')
SHOWN = ('roc_auc', 'ap_attack', 'ap_normal', 'fpr_at_recall_95', 'fpr_at_recall_99', 'fpr_default_threshold', 'fpr')
TOLERANCE = 1e-9


def new_metrics(y, margin):
    s = sweep(margin, y)
    return dict(ap_attack=float(average_precision_score(y == 1, margin)),
                ap_normal=float(average_precision_score(y == 0, -margin)),
                fpr_at_recall_95=fpr_at_recall(s, .95), fpr_at_recall_99=fpr_at_recall(s, .99),
                share_attack=float(np.mean(y == 1)), share_normal=float(np.mean(y == 0)))


def rebuild(data, parts, config, cfg, unit):
    """The unit's six final models, each checked against the weights hash stored by the run."""
    done = json.loads((unit/'complete.json').read_text(encoding='utf-8'))
    stored = pd.read_csv(unit/'models.csv')
    sha = stored.drop_duplicates('model').set_index('model').weights_sha256.to_dict()
    seed, repeat, family = done['seed'], done['repeat'], done['family']
    build = lambda assignment: ShardedUnlearner(data['train'], data['validation'], parts, assignment, seed,
                                                'shard_full', config, measure_payload=cfg['measure_payload'])
    clients = len(parts)
    base = build(assign_shards(cfg['shards'], clients))
    base.fit()
    requests = stream_requests(base, family, stream_config(cfg, repeat))
    if [hashlib.sha256(np.asarray(r['f'], np.int64).tobytes()).hexdigest() for r in requests] != \
            [r['f_sha256'] for r in done['requests']]:
        raise RuntimeError(f'{unit.name}: stream differs from the run')
    alive = base.alive.copy()
    for r in requests:
        alive[r['f']] = False
    retrain = fresh_ensemble(base, alive)
    retrain.fit()
    fixed = base.fork('shard_fixed')
    for r in requests:
        res = fixed.unlearn_batch([ForgetRequest(r['client'], r['f'])], 'shard_fixed')
        if not (res.exact and res.structure_ok):
            raise RuntimeError(f'{unit.name}: shard_fixed exactness check failed')
    single = build([list(range(clients))])
    single.fit()
    single_final = single.fork('shard_full')
    res = single_final.unlearn_batch([ForgetRequest(r['client'], r['f']) for r in requests], 'shard_full')
    if not (res.exact and res.structure_ok):
        raise RuntimeError(f'{unit.name}: retrain_single exactness check failed')
    finals = {'original': base, 'retrain': retrain, 'shard_full': retrain, 'shard_fixed': fixed,
              'original_single': single, 'retrain_single': single_final}
    for name, fed in finals.items():
        if json.dumps(weights_sha(fed), sort_keys=True) != sha[name]:
            raise RuntimeError(f'{unit.name}: {name} weights differ from the run')
    return done, stored, finals


def run_unit(data, parts, config, cfg, unit):
    done, stored, finals = rebuild(data, parts, config, cfg, unit)
    rule, rows, worst = cfg['threshold_rule'], [], 0.
    for name, fed in finals.items():
        t = threshold(fed, rule)
        for s in eval_splits(cfg):
            y, margin = data[s]['y'], fed.margin(data[s]['X'])
            old = stored[(stored.model == name) & (stored.split == s)].iloc[0]
            got = dict(threshold=t, **quality(y, margin, t))
            for k in CHECKED:
                gap = abs(float(got[k]) - float(old[k]))
                worst = max(worst, gap)
                if gap > TOLERANCE:
                    raise RuntimeError(f'{unit.name}: {name}/{s}/{k} not reproduced ({got[k]} vs {old[k]})')
            rows.append(dict(seed=done['seed'], repeat=done['repeat'], family=done['family'], unit=unit.name, model=name,
                             split=s, threshold=t, **{k: float(old[k]) for k in CHECKED if k != 'threshold'},
                             **new_metrics(y, margin)))
    return rows, worst


def report(rows, out, resamples, seed):
    df = pd.DataFrame(rows)
    summary, diffs = [], []
    for s in df.split.unique():
        for name in ORDER:
            part = df[(df.split == s) & (df.model == name)].sort_values('unit')
            for k in CHECKED[1:] + NEW:
                mean, lo, hi = boot_mean(part[k], resamples, seed)
                summary.append(dict(split=s, model=name, quantity=k, mean=mean, lo=lo, hi=hi, units=len(part)))
        for name, ref in REFERENCE.items():
            a = df[(df.split == s) & (df.model == name)].sort_values('unit').set_index('unit')
            b = df[(df.split == s) & (df.model == ref)].sort_values('unit').set_index('unit')
            for k in ('roc_auc', 'ap_attack', 'ap_normal', 'fpr_at_recall_95', 'fpr_at_recall_99'):
                mean, lo, hi = boot_mean((a[k] - b[k]).to_numpy(), resamples, seed)
                diffs.append(dict(split=s, model=name, reference=ref, quantity=k, mean=mean, lo=lo, hi=hi))
    summary, diffs = pd.DataFrame(summary), pd.DataFrame(diffs)
    summary.to_csv(out/'summary.csv', index=False)
    diffs.to_csv(out/'differences.csv', index=False)
    vn = lambda x, d=4: f'{x:.{d}f}'.replace('.', ',')
    cell = lambda r, d=4: f"{vn(r['mean'], d)} [{vn(r['lo'], d)}; {vn(r['hi'], d)}]"
    head = {'roc_auc': 'ROC-AUC', 'ap_attack': 'AP (attack)', 'ap_normal': 'AP (normal)',
            'fpr_at_recall_95': 'FPR @ recall 0,95', 'fpr_at_recall_99': 'FPR @ recall 0,99',
            'fpr_default_threshold': 'FPR @ ngưỡng 0', 'fpr': 'FPR @ Youden'}
    lines = ['# Bảng FU: chỉ số không phụ thuộc ngưỡng (bổ sung sau lần chạy)', '',
             f'Sinh bởi `scripts/fu_table_ap/run_fu_table_ap.py`, {len(df.unit.unique())} đơn vị. Model được dựng lại và '
             'chỉ dùng khi hash trọng số trùng `models.csv` và mọi chỉ số đã lưu được tái lập. Trung bình theo đơn vị '
             f'[bootstrap 95 %, {resamples} lần, seed {seed}]. Không thuộc protocol; mô tả, không chỉnh gì theo nó.', '']
    for s in df.split.unique():
        part = summary[summary.split == s].set_index(['model', 'quantity'])
        share = part.loc[('retrain', 'share_normal')]['mean']
        lines += [f'## {s}', '', f'Tỉ lệ normal {vn(share)}, tỉ lệ attack {vn(1 - share)}: đây là AP của một bộ phân '
                  'loại ngẫu nhiên khi lớp dương là normal / attack.', '',
                  '| Mô hình | ' + ' | '.join(head[k] for k in SHOWN) + ' |', '|---|' + '---:|'*len(SHOWN)]
        lines += [f'| `{n}` | ' + ' | '.join(cell(part.loc[(n, k)]) for k in SHOWN) + ' |' for n in ORDER]
        d = diffs[diffs.split == s]
        lines += ['', 'Chênh lệch ghép cặp theo đơn vị (model − tham chiếu):', '',
                  '| Mô hình | Tham chiếu | Δ ROC-AUC | Δ AP (attack) | Δ AP (normal) | Δ FPR @ recall 0,95 | Δ FPR @ recall 0,99 |',
                  '|---|---|---:|---:|---:|---:|---:|']
        for name, ref in REFERENCE.items():
            q = d[d.model == name].set_index('quantity')
            lines.append(f'| `{name}` | `{ref}` | ' + ' | '.join(cell(q.loc[k]) for k in (
                'roc_auc', 'ap_attack', 'ap_normal', 'fpr_at_recall_95', 'fpr_at_recall_99')) + ' |')
        lines.append('')
    (out/'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--only', nargs='*', default=None, help='unit names (smoke)')
    args = parser.parse_args(argv)
    lock = json.loads((args.run/'protocol_lock.json').read_text(encoding='utf-8'))
    cfg = lock['config']
    data, _ = load_data(cfg)
    if data_content_sha256(data, tuple(lock['data_splits'])) != lock['data_content_sha256']:
        raise ValueError('data content differs from the FU-table run')
    prefer_performance()            # this process only: no power throttling (speed only; results do not depend on it)
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    parts = partition(data['train']['y'], 42, .5, 20)
    if [len(p) for p in parts] != EXPECTED_CLIENT_ROWS:
        raise ValueError('client row counts differ from the frozen partition')
    config = ShardConfig.from_train_config(CONFIGS[cfg['train_config']], min_clients_design=4, merge_below=3)
    units = sorted(p for p in (args.run/'units').iterdir() if (p/'complete.json').exists())
    if args.only:
        units = [u for u in units if u.name in args.only]
    (args.output/'units').mkdir(parents=True, exist_ok=True)
    rows, worst = [], 0.
    for unit in units:
        path = args.output/'units'/f'{unit.name}.csv'
        if path.exists():
            rows += pd.read_csv(path).to_dict('records')
            continue
        tick = time.perf_counter()
        unit_rows, gap = run_unit(data, parts, config, cfg, unit)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(unit_rows).to_csv(path, index=False)
        rows += unit_rows
        worst = max(worst, gap)
        print(json.dumps(dict(unit=unit.name, seconds=round(time.perf_counter()-tick, 1), max_gap=gap)), flush=True)
    a = cfg['analysis']
    report(rows, args.output, a['bootstrap_resamples'], a['bootstrap_seed'])
    write_json(args.output/'complete.json', dict(units=len(units), run=args.run.as_posix(), max_reproduction_gap=worst,
                                                 tolerance=TOLERANCE, weights_hash_checked=True,
                                                 ended_local=time.strftime('%Y-%m-%dT%H:%M:%S')))


if __name__ == '__main__':
    with keep_awake():
        main()

"""Dose-response of deletions: how much, and what, must be deleted before the retrained model behaves differently from the
original. No DT and no timing: every condition is one retrain of the S-shard ensemble from scratch on D \\ F (the model
that exact unlearning must equal), compared with the original model of the same seed.

    python scripts/fu_dose/run_fu_dose.py results/fu_dose --seeds 77042 77043 77044 77045 77046 --jobs 5
    python scripts/fu_dose/run_fu_dose.py results/fu_dose --summarize

Conditions, per seed:
- `noise`: the original recipe on all of D with other seeds (every shard seed + 1): how much two equally valid models differ;
- `random_<p>`: p in {1, 5, 10, 25, 50} % of the train rows, uniformly at random (rng [seed, p]);
- `type_<t>`: every train row of attack type t (9 types; type from metadata.csv);
- `clients_<k>`: k in {1, 2, 5} whole clients, uniformly at random (rng [seed, 1000 + k]).
Shard structure is kept (no merge rule); a shard left without rows leaves the ensemble. The threshold is re-chosen on
validation (Youden) for every model. Utility on calibration; per-type recall on calibration and validation (types with
few calibration rows are read on validation). The test split is not loaded.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

DATA = ROOT/'data/processed/connected_v3_auxfit_log1p_seed42'
FRACTIONS = (1, 5, 10, 25, 50)
CLIENT_COUNTS = (1, 2, 5)
SHARDS, CLIENTS, RULE = 4, 20, 'youden'
MIN_CAL_ROWS = 100          # per-type recall read on validation below this many calibration rows


def load():
    from scripts.shard.shard_v3 import EXPECTED_CLIENT_ROWS, load_protocol_data
    from src.data.federated import partition
    from src.data.prepare_log1p import check_numeric_transform
    check_numeric_transform(DATA, 'append_log1p')
    data, manifest = load_protocol_data(DATA)
    meta = pd.read_csv(DATA/'metadata.csv', usecols=['row_id', 'type']).set_index('row_id')['type']
    types = {s: meta.reindex(data[s]['row_id'].astype(str)).to_numpy() for s in ('train', 'validation', 'calibration')}
    if any(pd.isna(t).any() for t in types.values()):
        raise ValueError('rows without a type in metadata.csv')
    parts = partition(data['train']['y'], 42, .5, CLIENTS)
    if [len(p) for p in parts] != EXPECTED_CLIENT_ROWS:
        raise ValueError('client row counts differ from the frozen partition')
    return data, manifest, types, parts


def train(base, alive, offset=0):
    """Every shard from a fresh initialisation (its seed + offset) for R_base rounds on its alive rows."""
    from src.fu.shard_exact import _Trainer
    fed = base.fork('shard_full')
    fed.alive, fed.shards, fed.pending = alive.copy(), [], []
    for j in range(len(fed.assignment)):
        idx = fed._shard_idx(fed.assignment, j)
        if not len(idx):
            fed.shards.append(None)
            continue
        trn = _Trainer(fed, j, idx, fed.seed + 1000*j + offset)
        for _ in range(fed.r_base):
            trn.step(None, None)
        fed.shards.append(trn.entry())
    return fed


def conditions(seed, data, types, parts):
    """name -> (kind, dose, deleted train rows)."""
    n = len(data['train']['y'])
    out = {'noise': ('noise', 0., np.empty(0, np.int64))}
    for p in FRACTIONS:
        rng = np.random.default_rng([seed, p])
        out[f'random_{p}'] = ('random', p, np.sort(rng.choice(n, int(round(n*p/100)), replace=False)))
    for t in sorted(set(types['train']) - {'normal'}):
        out[f'type_{t}'] = ('type', t, np.flatnonzero(types['train'] == t))
    for k in CLIENT_COUNTS:
        chosen = np.random.default_rng([seed, 1000+k]).choice(CLIENTS, k, replace=False)
        out[f'clients_{k}'] = ('clients', k, np.sort(np.concatenate([parts[c] for c in chosen])))
    return out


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
    owner_shard = np.empty(CLIENTS, int)
    for j, a in enumerate(base.assignment_initial):
        owner_shard[a] = j
    shard_of_row = owner_shard[base.owner]
    all_alive = np.ones(len(data['train']['y']), bool)
    started = time.perf_counter()
    original = train(base, all_alive)
    cal, val = data['calibration'], data['validation']

    def view(fed, forget):
        t = threshold(fed, RULE)
        mc, mv = fed.margin(cal['X']), fed.margin(val['X'])
        mf = fed.margin(data['train']['X'][forget]) if len(forget) else np.empty(0)
        return dict(t=t, mc=mc, mv=mv, mf=mf, q=quality(cal['y'], mc, t))

    o_all = view(original, np.empty(0, np.int64))
    rows, per_type = [], []
    for name, (kind, dose, forget) in conditions(seed, data, types, parts).items():
        alive = all_alive.copy()
        alive[forget] = False
        model = train(base, alive, offset=1 if kind == 'noise' else 0)
        m = view(model, forget)
        mf_orig = original.margin(data['train']['X'][forget]) if len(forget) else np.empty(0)
        touched = sorted(set(shard_of_row[forget].tolist()))
        alive_rows_touched = int(sum(alive[shard_of_row == j].sum() for j in touched))
        row = dict(seed=seed, condition=name, kind=kind, dose=dose, deleted_rows=int(len(forget)),
                   deleted_pct=100*len(forget)/len(alive), shards_touched=len(touched),
                   exact_cost_vs_full_retrain=alive_rows_touched/max(1, int(alive.sum())),
                   shards_in_ensemble=len(model.included()),
                   agree_cal=float(np.mean((m['mc'] >= m['t']) == (o_all['mc'] >= o_all['t']))),
                   mae_prob_cal=float(np.abs(expit(m['mc'])-expit(o_all['mc'])).mean()),
                   mae_prob_forget=float(np.abs(expit(m['mf'])-expit(mf_orig)).mean()) if len(forget) else np.nan,
                   flagged_forget_original=float(np.mean(mf_orig >= o_all['t'])) if len(forget) else np.nan,
                   flagged_forget_after=float(np.mean(m['mf'] >= m['t'])) if len(forget) else np.nan,
                   threshold=m['t'], threshold_original=o_all['t'])
        for key in ('macro_f1', 'fpr', 'recall_attack', 'roc_auc'):
            row[key] = m['q'][key]
            row[f'd_{key}'] = m['q'][key]-o_all['q'][key]
        rows.append(row)
        for split, mm, mo in (('calibration', m['mc'], o_all['mc']), ('validation', m['mv'], o_all['mv'])):
            for t in sorted(set(types[split]) - {'normal'}):
                mask = types[split] == t
                per_type.append(dict(seed=seed, condition=name, split=split, type=t, rows=int(mask.sum()),
                                     recall=float(np.mean(mm[mask] >= m['t'])),
                                     recall_original=float(np.mean(mo[mask] >= o_all['t']))))
        print(json.dumps(dict(seed=seed, condition=name, deleted=int(len(forget)), agree=round(row['agree_cal'], 4),
                              d_f1=round(row['d_macro_f1'], 4))), flush=True)
    d = Path(out_dir)/f'seed_{seed}'
    d.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(d/'conditions.csv', index=False)
    pd.DataFrame(per_type).to_csv(d/'types.csv', index=False)
    (d/'complete.json').write_text(json.dumps(dict(seed=seed, seconds=time.perf_counter()-started,
                                                   original=dict(threshold=o_all['t'], **o_all['q']))), encoding='utf-8')
    return seed


def summarize(out):
    cond = pd.concat([pd.read_csv(f) for f in sorted(out.glob('seed_*/conditions.csv'))], ignore_index=True)
    types = pd.concat([pd.read_csv(f) for f in sorted(out.glob('seed_*/types.csv'))], ignore_index=True)
    seeds = sorted(cond.seed.unique())
    order = (['noise'] + [f'random_{p}' for p in FRACTIONS] + [f'clients_{k}' for k in CLIENT_COUNTS]
             + sorted(c for c in cond.condition.unique() if c.startswith('type_')))

    def mr(x, digits=4, pct=False):
        x = np.asarray(x, float)
        x = x[~np.isnan(x)]
        if not len(x):
            return '–'
        f = (lambda v: f'{100*v:.{digits}f}') if pct else (lambda v: f'{v:+.{digits}f}' if digits else f'{v:.0f}')
        return f'{f(x.mean())} [{f(x.min())}, {f(x.max())}]' if len(x) > 1 else f(x.mean())

    cal_rows = types[(types.split == 'calibration') & (types.seed == seeds[0]) & (types.condition == 'noise')].set_index('type').rows
    read_on = {t: ('calibration' if cal_rows.get(t, 0) >= MIN_CAL_ROWS else 'validation') for t in cal_rows.index}
    lines = ['# Đường cong liều – đáp ứng của việc xóa dữ liệu', '',
             f'Sinh bởi `scripts/fu_dose/run_fu_dose.py --summarize` từ `{out.as_posix()}`. Seed: {", ".join(map(str, seeds))}. '
             'Ô = trung bình [nhỏ nhất, lớn nhất] qua các seed. Mỗi điều kiện: ensemble 4 shard train lại từ đầu trên D \\ F, '
             'so với model original cùng seed (`noise`: cùng dữ liệu, seed khác). Utility trên calibration; ngưỡng chọn lại trên '
             'validation. Không nạp tập test.', '',
             '## Mọi điều kiện', '',
             '| Điều kiện | Dòng xóa (% train) | Shard bị chạm | Chi phí unlearn chính xác / retrain toàn bộ | Trùng dự đoán với original (cal) | '
             'MAE P(attack) cal | MAE P(attack) trên F | Δ macro-F1 | Δ FPR | Δ recall attack | Δ ROC-AUC |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in order:
        g = cond[cond.condition == c]
        lines.append(f"| `{c}` | {g.deleted_pct.mean():.2f} | {g.shards_touched.mean():.1f} | {g.exact_cost_vs_full_retrain.mean():.2f} | "
                     f"{mr(g.agree_cal, 2, pct=True)} % | {mr(g.mae_prob_cal)} | {mr(g.mae_prob_forget)} | {mr(g.d_macro_f1)} | "
                     f"{mr(g.d_fpr)} | {mr(g.d_recall_attack)} | {mr(g.d_roc_auc)} |")
    lines += ['', '## Xóa trọn một loại tấn công: recall của chính loại đó', '',
              f'Recall đọc trên calibration, hoặc trên validation nếu calibration có ít hơn {MIN_CAL_ROWS} dòng của loại đó. '
              '"Nhiễu" = chênh recall của loại đó giữa hai model cùng dữ liệu, khác seed (trị tuyệt đối lớn nhất qua seed). '
              '"Gắn cờ trên F" = tỉ lệ dòng train đã xóa vẫn bị đoán là tấn công.', '',
              '| Loại | Dòng train xóa (%) | Đọc trên (số dòng) | Recall original | Recall sau khi xóa | Δ recall | Nhiễu \\|Δ\\| | Gắn cờ trên F: trước → sau |',
              '|---|---:|---|---:|---:|---:|---:|---:|']
    for c in sorted(x for x in order if x.startswith('type_')):
        t = c[5:]
        split = read_on.get(t, 'validation')
        g = types[(types.condition == c) & (types.type == t) & (types.split == split)]
        noise = types[(types.condition == 'noise') & (types.type == t) & (types.split == split)]
        k = cond[cond.condition == c]
        lines.append(f"| `{t}` | {k.deleted_pct.mean():.2f} | {split} ({int(g.rows.iloc[0])}) | {mr(g.recall_original, 4, pct=False).replace('+', '')} | "
                     f"{mr(g.recall, 4).replace('+', '')} | {mr(g.recall-g.recall_original)} | {np.abs(noise.recall-noise.recall_original).max():.4f} | "
                     f"{k.flagged_forget_original.mean():.4f} → {k.flagged_forget_after.mean():.4f} |")
    (out/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    cond.to_csv(out/'conditions_all.csv', index=False)
    types.to_csv(out/'types_all.csv', index=False)
    print(f'wrote {out/"summary.md"}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='*', default=[77042, 77043, 77044, 77045, 77046])
    parser.add_argument('--jobs', type=int, default=5)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args(argv)
    if args.summarize:
        summarize(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    data, manifest, _, _ = load()
    from scripts.shard.shard_v2 import data_content_sha256
    run = dict(seeds=args.seeds, fractions=FRACTIONS, client_counts=CLIENT_COUNTS, shards=SHARDS, clients=CLIENTS, rule=RULE,
               train_config='standard', threads_per_seed=2, data_dir=DATA.relative_to(ROOT).as_posix(),
               data_content_sha256=data_content_sha256(data), test_loaded=False,
               script_sha256_lf=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
               git_head=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               python=platform.python_version(), started_local=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (args.output/'run.json').write_text(json.dumps(run, indent=1), encoding='utf-8')
    todo = [s for s in args.seeds if not (args.output/f'seed_{s}'/'complete.json').exists()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for seed in pool.map(run_seed, [(s, str(args.output)) for s in todo]):
            print(json.dumps(dict(seed=seed, status='complete')), flush=True)
    summarize(args.output)


if __name__ == '__main__':
    main()

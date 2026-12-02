"""Tables of an FU-table run (docs/fu_table_plan.md) from <run>/units/*/{models,timing}.csv. Descriptive: no hypothesis tests.

    python scripts/fu_table/make_fu_table.py results/fu_table

Writes <run>/table.md, table_models.csv (one row per model, quantity and evaluation split), table_differences.csv (paired
by unit, against the retrain of the same architecture) and latency.csv (per request and load). Means: over units, with
a percentile bootstrap 95% interval over units. Quantiles of per-request times: pooled over every request of every unit,
interval by resampling units (each unit keeps all its requests). FIFO latency: one worker, first come first served, one
request per operation, arrival times of the unit's stream scaled by load x F, service = measured seconds of that request.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ['original', 'retrain', 'shard_full', 'shard_fixed', 'original_single', 'retrain_single']
LABEL = {'original': 'Original (trước khi xóa)', 'retrain': 'Retrain từ đầu trên D \\ F (chuẩn)',
         'shard_full': 'Unlearn `shard_full`', 'shard_fixed': 'Unlearn `shard_fixed`',
         'original_single': 'Original, model đơn (không shard)', 'retrain_single': 'Retrain, model đơn (không shard)'}
SPLIT_LABEL = {'calibration': 'calibration', 'test': 'test (chưa từng dùng trước lần chạy này)'}
SERVED = ('shard_full', 'shard_fixed', 'retrain')
REFERENCES = ('retrain', 'retrain_single')
# Independent of the evaluation split (weights, forget set).
MATCH = [('bit_exact_vs_reference', 'Trùng bit với retrain', 3),
         ('bit_exact_own_schedule', 'Trùng bit với retrain cùng số vòng', 3),
         ('agree_forget', 'Trùng dự đoán với retrain trên F', 4),
         ('mae_prob_forget', 'MAE P(attack) trên F so với retrain', 4)]
UTILITY = [('agree_eval', 'Trùng dự đoán với retrain', 4), ('macro_f1', 'Macro-F1', 4), ('fpr', 'FPR', 4),
           ('recall_attack', 'Recall attack', 4), ('roc_auc', 'ROC-AUC', 4)]
DIFFS = [('macro_f1', 'Δ macro-F1'), ('fpr', 'Δ FPR'), ('recall_attack', 'Δ recall attack'), ('roc_auc', 'Δ ROC-AUC')]
AGAINST_ITSELF = {'bit_exact_vs_reference', 'agree_forget', 'mae_prob_forget', 'agree_eval'}   # 'chuẩn' on reference rows


def fifo_latency(arrivals, service):
    """One worker, first come first served, one request per operation: latency_i = finish_i - arrival_i."""
    finish, out = -np.inf, []
    for a, s in zip(arrivals, service):
        finish = max(a, finish)+s
        out.append(finish-a)
    return np.asarray(out)


def boot_mean(values, resamples, seed):
    x = np.asarray(values, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (resamples, len(x)))].mean(1)
    return float(x.mean()), *map(float, np.percentile(means, [2.5, 97.5]))


def boot_quantile(groups, q, resamples, seed):
    """q-quantile of the pooled values of all groups; interval by resampling whole groups (units)."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    if not groups:
        return np.nan, np.nan, np.nan
    point = float(np.quantile(np.concatenate(groups), q))
    rng = np.random.default_rng(seed)
    draws = [np.quantile(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]), q)
             for _ in range(resamples)]
    return point, *map(float, np.percentile(draws, [2.5, 97.5]))


def fmt(triple, digits):
    point, lo, hi = triple
    if np.isnan(point):
        return '–'
    if lo == hi == point:
        return f'{point:.{digits}f}'
    return f'{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]'


def load(run):
    models, timing, units = [], [], []
    for done in sorted((run/'units').glob('*/complete.json')):
        meta = json.loads(done.read_text(encoding='utf-8'))
        unit = done.parent.name
        units.append(dict(unit=unit, seed=meta['seed'], family=meta['family'], F=meta['reference_full_seconds'],
                          fit_seconds=meta['fit_seconds'], single_fit_seconds=meta['single_fit_seconds']))
        models.append(pd.read_csv(done.parent/'models.csv').assign(unit=unit))
        timing.append(pd.read_csv(done.parent/'timing.csv').assign(unit=unit))
    if not units:
        raise FileNotFoundError(f'no completed unit in {run}/units')
    return pd.concat(models, ignore_index=True), pd.concat(timing, ignore_index=True), pd.DataFrame(units)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    args = parser.parse_args(argv)
    run = args.run
    cfg = json.loads((run/'protocol_lock.json').read_text(encoding='utf-8'))['config']
    B, S, q = cfg['analysis']['bootstrap_resamples'], cfg['analysis']['bootstrap_seed'], cfg['analysis']['latency_quantile']
    splits = list(cfg['eval_splits'])
    models, timing, units = load(run)
    for key in ('bit_exact_vs_reference', 'bit_exact_own_schedule'):     # True / False / empty -> 1. / 0. / NaN
        models[key] = models[key].map(lambda v: np.nan if pd.isna(v) else float(str(v).lower() == 'true'))
    wide = {(name, s): models[(models.model == name) & (models.split == s)].set_index('unit').reindex(units.unit)
            for name in ORDER for s in splits}
    rows, diffs, latency = [], [], []

    for name in ORDER:
        for key, label, digits in MATCH:          # same on every split: take the first
            rows.append(dict(model=name, split='', quantity=key, label=label, digits=digits,
                             values=wide[(name, splits[0])][key]))
        for s in splits:
            for key, label, digits in UTILITY:
                rows.append(dict(model=name, split=s, quantity=key, label=label, digits=digits, values=wide[(name, s)][key]))

    for name in SERVED+('retrain_single',):
        per_unit = timing[timing.model == name].groupby('unit')
        rows.append(dict(model=name, split='', quantity='seconds_mean', label='Thời gian xử lý / yêu cầu (s)', digits=2,
                         values=per_unit.seconds.mean().reindex(units.unit)))
        rows.append(dict(model=name, split='', quantity='rows_x_rounds_mean', label='Dòng × vòng / yêu cầu', digits=0,
                         values=per_unit.rows_x_rounds.mean().reindex(units.unit)))
        rows.append(dict(model=name, split='', quantity='seconds_q', label=f'p{round(q*100)} thời gian xử lý (s)', digits=2,
                         groups=[g.seconds.to_numpy() for _, g in per_unit]))
        if name in SERVED:
            for load_ in cfg['fifo_loads']:
                groups = []
                for unit, g in per_unit:
                    g = g.sort_values('request')
                    F = float(units.set_index('unit').loc[unit, 'F'])
                    lat = fifo_latency(g.arrival.to_numpy()*load_*F, g.seconds.to_numpy())
                    groups.append(lat)
                    latency += [dict(unit=unit, model=name, load=load_, request=int(r), latency=float(v))
                                for r, v in zip(g.request, lat)]
                rows.append(dict(model=name, split='', quantity=f'fifo_q_load{load_:g}',
                                 label=f'p{round(q*100)} độ trễ FIFO, tải {load_:g} F (s)', digits=2, groups=groups))

    table = []
    for row in rows:
        triple = boot_quantile(row['groups'], q, B, S) if 'groups' in row else boot_mean(row['values'], B, S)
        table.append(dict(model=row['model'], split=row['split'], quantity=row['quantity'], label=row['label'],
                          digits=row['digits'], mean=triple[0], lo=triple[1], hi=triple[2]))
    table = pd.DataFrame(table)

    pairs = [(m, 'retrain') for m in ('original', 'shard_full', 'shard_fixed')] + [('original_single', 'retrain_single'),
                                                                                 ('retrain_single', 'retrain')]
    for s in splits:
        for a, b in pairs:
            for key, label in DIFFS:
                mean, lo, hi = boot_mean(wide[(a, s)][key]-wide[(b, s)][key], B, S)
                diffs.append(dict(model=a, against=b, split=s, quantity=key, label=label, mean=mean, lo=lo, hi=hi))
    t = timing[timing.model.isin(SERVED)].groupby(['unit', 'model'])[['seconds', 'rows_x_rounds']].mean().unstack('model')
    for name in ('shard_full', 'shard_fixed'):
        for key, label in (('seconds', 'Retrain / unlearn, thời gian'), ('rows_x_rounds', 'Retrain / unlearn, dòng × vòng')):
            mean, lo, hi = boot_mean((t[key]['retrain']/t[key][name]).reindex(units.unit), B, S)
            diffs.append(dict(model=name, against='retrain', split='', quantity=f'speedup_{key}', label=label,
                              mean=mean, lo=lo, hi=hi))
    diffs = pd.DataFrame(diffs)
    table.to_csv(run/'table_models.csv', index=False)
    diffs.to_csv(run/'table_differences.csv', index=False)
    pd.DataFrame(latency).to_csv(run/'latency.csv', index=False)

    def cell(name, key, split=''):
        if name in REFERENCES and key in AGAINST_ITSELF:
            return 'chuẩn'
        r = table[(table.model == name) & (table.quantity == key) & (table.split == split)]
        return fmt((r.iloc[0]['mean'], r.iloc[0]['lo'], r.iloc[0]['hi']), int(r.iloc[0]['digits'])) if len(r) else '–'

    def dcell(name, against, key, split='', digits=4):
        r = diffs[(diffs.model == name) & (diffs.against == against) & (diffs.quantity == key) & (diffs.split == split)]
        return fmt((r.iloc[0]['mean'], r.iloc[0]['lo'], r.iloc[0]['hi']), digits) if len(r) else '–'

    complete = (run/'complete.json').exists() or len(units) == len(cfg['seeds'])*len(cfg['families'])
    lines = ['# Bảng FU: unlearn chính xác theo shard so với retrain và original', '',
             f"Sinh bởi `scripts/fu_table/make_fu_table.py` từ `{run.as_posix()}`. Protocol: `docs/fu_table_plan.md`.", '']
    if cfg.get('smoke'):
        lines += ['> **SMOKE, không phải bằng chứng.** Chỉ kiểm tra đường ống và thời gian chạy.', '']
    lines += [f"- Đơn vị: {len(units)} (seed × họ chuỗi){'' if complete else ', **chưa đủ**'}; {cfg['requests']} yêu cầu "
              f"sample-level mỗi chuỗi, xử lý lần lượt từng yêu cầu. Tập đánh giá: {', '.join(splits)}.",
              f"- Ô = trung bình theo đơn vị [khoảng tin cậy bootstrap 95 % theo đơn vị]. Phân vị p{round(q*100)}: gộp mọi yêu cầu, "
              "khoảng tin cậy bằng lấy mẫu lại đơn vị.",
              '- "Retrain" của các hàng ensemble là ensemble S shard train lại từ đầu trên dữ liệu còn lại (cùng seed, R_base vòng); '
              'của các hàng model đơn là model đơn train lại từ đầu. F = các dòng train đã xóa.', '',
              '## Độ khớp với retrain', '',
              '| Mô hình | ' + ' | '.join(label for _, label, _ in MATCH) + ' |', '|---|' + '---:|'*len(MATCH)]
    for name in ORDER:
        lines.append(f'| {LABEL[name]} | ' + ' | '.join(cell(name, key) for key, _, _ in MATCH) + ' |')
    for s in splits:
        lines += ['', f'## Utility trên {SPLIT_LABEL[s]}', '',
                  '| Mô hình | ' + ' | '.join(label for _, label, _ in UTILITY) + ' |', '|---|' + '---:|'*len(UTILITY)]
        for name in ORDER:
            lines.append(f'| {LABEL[name]} | ' + ' | '.join(cell(name, key, s) for key, _, _ in UTILITY) + ' |')
        lines += ['', f'Chênh lệch ghép cặp theo đơn vị ({s}):', '',
                  '| Mô hình | So với | ' + ' | '.join(label for _, label in DIFFS) + ' |', '|---|---|' + '---:|'*len(DIFFS)]
        for a, b in pairs:
            lines.append(f'| {LABEL[a]} | {LABEL[b]} | ' + ' | '.join(dcell(a, b, key, s) for key, _ in DIFFS) + ' |')
    cost_keys = [k for k in ['seconds_mean', 'seconds_q'] + [f'fifo_q_load{l:g}' for l in cfg['fifo_loads']]
                 + ['rows_x_rounds_mean'] if (table.quantity == k).any()]
    cost_labels = [table[table.quantity == k].label.iloc[0] for k in cost_keys]
    lines += ['', '## Chi phí và độ trễ', '', '| Mô hình | ' + ' | '.join(cost_labels) + ' |', '|---|' + '---:|'*len(cost_labels)]
    for name in ('retrain', 'shard_full', 'shard_fixed', 'retrain_single'):
        lines.append(f'| {LABEL[name]} | ' + ' | '.join(cell(name, k) for k in cost_keys) + ' |')
    lines += ['', '| Unlearn | Retrain / unlearn, thời gian | Retrain / unlearn, dòng × vòng |', '|---|---:|---:|']
    for name in ('shard_full', 'shard_fixed'):
        lines.append(f'| {LABEL[name]} | {dcell(name, "retrain", "speedup_seconds", digits=2)}× | '
                     f'{dcell(name, "retrain", "speedup_rows_x_rounds", digits=2)}× |')
    lines += ['', 'Thời gian xử lý = thao tác + chọn lại ngưỡng trên validation. `retrain_single` chỉ chạy một lần mỗi đơn vị '
              '(sau yêu cầu cuối), nên không có độ trễ FIFO. Độ trễ FIFO tính từ thời gian đo được, một yêu cầu mỗi thao tác, '
              'không gom lô (khác arm `immediate` của C1/C2).', '',
              f"Thời gian fit original: ensemble {units.fit_seconds.mean():.2f} s, model đơn {units.single_fit_seconds.mean():.2f} s "
              f"(trung bình); F (thời gian full của shard lớn nhất) {units.F.mean():.2f} s."]
    (run/'table.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'{len(units)} units; wrote {run/"table.md"}')


if __name__ == '__main__':
    main()

"""Tables of docs/fu_v3_log1p_plan.md from a run of run_fu_v3_log1p.py.

    python scripts/fu_v3_log1p/make_tables.py results/fu_v3_log1p

Reads protocol_lock.json and stream_<family>/{steps.csv, exactness.csv, stream.json, run.json}, and the paired v3 run
(results/shard_v3/stream_<family>/steps.csv, S = 4, same seeds). Writes into the run directory: tables.md,
chapter4_fu.tex, final_states.csv, costs.csv, differences.csv, paired_v3.csv, trajectory.csv, checks.json.
Final state = after request K (batch_full_W: after its last window; single model: the reference at step K).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

IMMEDIATE = ('none', 'shard_full', 'shard_fixed', 'utility_stop')
BATCHES = ('batch_full_2', 'batch_full_5')
SINGLE = 'full_retrain_single'
QUALITY_MODELS = (SINGLE, 'shard_full', 'shard_fixed', 'utility_stop')
DETERMINISTIC_COST = ('shard_full', 'shard_fixed') + BATCHES
LABEL = {SINGLE: 'Model đơn', 'none': 'Original (không xóa)', 'shard_full': 'Shard Full', 'shard_fixed': 'Shard Fixed',
         'utility_stop': 'Utility Stop', 'batch_full_2': 'Batch Full 2', 'batch_full_5': 'Batch Full 5'}
FAMILY = {'proportional': 'Proportional', 'spread': 'Spread', 'concentrated': 'Concentrated'}
FREE = ('cal_roc_auc', 'cal_ap_normal', 'cal_ap_attack', 'cal_fpr_at_recall_95', 'cal_fpr_at_recall_99')
DIFFS = (('shard_full', SINGLE), ('shard_fixed', 'shard_full'), ('utility_stop', 'shard_full'), ('none', SINGLE))


def truthy(v):
    return v is True or v is np.True_ or (isinstance(v, str) and v.strip().lower() == 'true') or \
        (isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v) and bool(v))


def falsy(v):
    return v is False or v is np.False_ or (isinstance(v, str) and v.strip().lower() == 'false') or \
        (isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v) and not bool(v))


def final_states(steps, K):
    parts = [steps[steps.policy.isin(IMMEDIATE) & (steps.kind == 'request') & (steps.step == K)],
             steps[(steps.policy == SINGLE) & (steps.kind == 'reference') & (steps.step == K)]]
    batch = steps[steps.policy.isin(BATCHES) & (steps.kind == 'batch_end')]
    parts.append(batch.sort_values(['time', 'step']).groupby(['family', 'seed', 'policy'], sort=False).tail(1))
    return pd.concat(parts, ignore_index=True).sort_values(['family', 'policy', 'seed']).reset_index(drop=True)


def single_cost(requests, client_rows, rounds):
    """rows x rounds of the single model retrained from scratch after every request (the chapter's C_single)."""
    alive, total = int(sum(client_rows)), 0
    for r in requests:
        alive -= int(r['rows'])
        total += rounds*alive
    return total


def boot(x, resamples, seed):
    x = np.asarray(x, float)
    means = x[np.random.default_rng(seed).integers(0, len(x), size=(resamples, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sd(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1)) if len(x) > 1 else float('nan')


def num(x, d, tex=False, sign=False):
    if x is None or pd.isna(x):
        return '–'
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return s.replace('.', '{,}' if tex else ',')


def pm(mean, dev, d, tex=False):
    if tex:
        return f'${num(mean, d, True)}$' if pd.isna(dev) else f'${num(mean, d, True)}\\pm{num(dev, d, True)}$'
    return num(mean, d) if pd.isna(dev) else f'{num(mean, d)} ± {num(dev, d)}'


def note(text):
    return '    \\par\\smallskip\n    \\begin{minipage}{\\textwidth}\\footnotesize\n    ' + text + '\n    \\end{minipage}\n'


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] + ['---:']*(len(header)-1)) + '|']
    return '\n'.join(out + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])


def load(run):
    lock = json.loads((run/'protocol_lock.json').read_text(encoding='utf-8'))
    cfg = lock['config']
    steps, exact, streams, rounds = [], [], {}, None
    for family in cfg['families']:
        d = run/f'stream_{family}'
        steps.append(pd.read_csv(d/'steps.csv'))
        exact.append(pd.read_csv(d/'exactness.csv'))
        streams[family] = json.loads((d/'stream.json').read_text(encoding='utf-8'))
        rounds = json.loads((d/'run.json').read_text(encoding='utf-8'))['train_config']['fl']['rounds']
    return cfg, pd.concat(steps, ignore_index=True), pd.concat(exact, ignore_index=True), streams, rounds


def paired_v3(cfg, K):
    frames = []
    for family in cfg['families']:
        path = ROOT/cfg['paired_run']/f'stream_{family}'/'steps.csv'
        if path.exists():
            s = pd.read_csv(path)
            frames.append(s[(s.S == cfg['shards']) & s.seed.isin(cfg['seeds'])])
    return final_states(pd.concat(frames, ignore_index=True), K) if frames else None


def main(argv=None):
    run = Path((argv or sys.argv[1:])[0]).resolve()
    cfg, steps, exact, streams, rounds = load(run)
    B, bseed = cfg['analysis']['bootstrap_resamples'], cfg['analysis']['bootstrap_seed']
    families, K, n = cfg['families'], len(next(iter(streams.values()))['requests']), len(cfg['seeds'])
    final = final_states(steps, K)
    final.to_csv(run/'final_states.csv', index=False)
    checks = {}

    # costs, relative to the single model retrained after every request
    cs = {f: single_cost(streams[f]['requests'], streams[f]['client_rows'], rounds) for f in families}
    final['cost_pct'] = 100*final.rows_x_rounds/final.family.map(cs)
    costs = final[final.policy != SINGLE].groupby(['family', 'policy']).cost_pct.agg(['mean', sd, 'min', 'max']).reset_index()
    costs.to_csv(run/'costs.csv', index=False)
    v3 = paired_v3(cfg, K)
    if v3 is not None and cfg['train_config'] == 'standard':
        a = final[final.policy.isin(DETERMINISTIC_COST)].set_index(['family', 'seed', 'policy']).rows_x_rounds
        b = v3[v3.policy.isin(DETERMINISTIC_COST)].set_index(['family', 'seed', 'policy']).rows_x_rounds
        checks['deterministic_costs_equal_v3'] = bool(len(a) == len(b) and a.sort_index().equals(b.reindex(a.index).sort_index()))

    # exactness
    ops = steps[(steps.policy != 'none') & (steps.policy != SINGLE) & steps.kind.isin(['request', 'batch_end'])]
    ops = ops[ops.exact.notna()]
    exact_rows = []
    for policy in ('shard_full', 'shard_fixed', 'utility_stop') + BATCHES:
        o, e = ops[ops.policy == policy], exact[exact.policy == policy]
        bad = int((o.exact.map(falsy) | o.structure_ok.map(falsy)).sum())
        ok_end = int((e.bit_exact.map(truthy) & e.structure_ok_end.map(truthy) & e.included_equals_active.map(truthy)
                      & e.exact.map(truthy)).sum())
        match = int(e.batch_matches_shard_full.map(truthy).sum()) if policy in BATCHES else None
        exact_rows.append(dict(policy=policy, states=len(o), failures=bad, final_bit_exact=ok_end, chains=len(e),
                               batch_matches_shard_full=match))
    checks['exactness'] = exact_rows
    q = final.set_index(['family', 'seed', 'policy'])
    for W in BATCHES:      # final quality of a batch policy equals shard_full when the weights are equal
        checks[f'{W}_final_quality_equals_shard_full'] = bool(np.allclose(
            q.xs(W, level='policy').cal_macro_f1.sort_index(), q.xs('shard_full', level='policy').cal_macro_f1.sort_index()))

    # latency of the batch policies (identical across families and seeds: arrival times do not change)
    lat = steps[steps.policy.isin(BATCHES) & (steps.kind == 'request')].groupby('policy').latency.agg(['mean', 'max'])

    # utility_stop details
    us = steps[(steps.policy == 'utility_stop') & (steps.kind == 'request')]
    us_rows = []
    for family in families:
        u = us[us.family == family]
        us_rows.append(dict(family=family, phase1_rounds_mean=float(u.phase1_rounds.mean()),
                            fallback_rounds_per_chain=float(u.groupby('seed').fallback_rounds.sum().mean()),
                            condition_unmet_steps=int(u.condition_met.map(falsy).sum())))

    # paired differences (bootstrap over seeds; pooled = over the 30 family x seed chains)
    diffs = []
    for a_, b_ in DIFFS:
        for family in families + ['pooled']:
            sub = final if family == 'pooled' else final[final.family == family]
            x = sub[sub.policy == a_].set_index(['family', 'seed'])
            y = sub[sub.policy == b_].set_index(['family', 'seed'])
            for metric in ('cal_macro_f1', 'cal_fpr', 'cal_roc_auc', 'cal_ap_normal', 'cal_fpr_at_recall_95'):
                d = (x[metric] - y[metric].reindex(x.index)).to_numpy()
                mean, lo, hi = boot(d, B, bseed)
                diffs.append(dict(candidate=a_, reference=b_, family=family, metric=metric, n=len(d), mean=mean,
                                  ci_low=lo, ci_high=hi, positive=int((d > 0).sum()), zero=int((d == 0).sum()),
                                  negative=int((d < 0).sum())))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(run/'differences.csv', index=False)

    # paired with v3 (z-score, margin 0)
    paired = []
    if v3 is not None:
        for family in families:
            for policy in QUALITY_MODELS + ('none',):
                new = final[(final.family == family) & (final.policy == policy)]
                old = v3[(v3.family == family) & (v3.policy == policy)]
                if len(old):
                    paired.append(dict(family=family, policy=policy, zscore_f1_t0=old.cal_macro_f1.mean(),
                                       zscore_fpr_t0=old.cal_fpr.mean(), log1p_f1_t0=new.cal_macro_f1_t0.mean(),
                                       log1p_fpr_t0=new.cal_fpr_t0.mean(), log1p_f1=new.cal_macro_f1.mean(),
                                       log1p_fpr=new.cal_fpr.mean(), log1p_recall=new.cal_recall_attack.mean(),
                                       zscore_recall_t0=old.cal_recall_attack.mean()))
    paired = pd.DataFrame(paired)
    paired.to_csv(run/'paired_v3.csv', index=False)

    # trajectory of the immediate policies and the single-model checkpoints
    traj = steps[(steps.policy.isin(IMMEDIATE) & (steps.kind == 'request')) | (steps.policy == SINGLE)]
    cols = ['cal_macro_f1', 'cal_fpr', 'cal_macro_f1_t0', 'cal_fpr_t0', 'cal_roc_auc']
    trajectory = pd.concat([traj.groupby(['family', 'policy', 'step'])[cols].mean().reset_index(),
                            traj.groupby(['policy', 'step'])[cols].mean().reset_index().assign(family='pooled')])
    trajectory.to_csv(run/'trajectory.csv', index=False)
    (run/'checks.json').write_text(json.dumps(checks, indent=1), encoding='utf-8')

    agg = lambda fam, pol, col: final[(final.family == fam) & (final.policy == pol)][col]
    # ---------------- Markdown ----------------
    md = [f'# Mục 4.1 trên pipeline log1p: bảng tự sinh\n',
          f'Sinh bởi `scripts/fu_v3_log1p/make_tables.py` từ `{run.relative_to(ROOT).as_posix() if run.is_relative_to(ROOT) else run}`. '
          f'{len(cfg["seeds"])} seed × {len(families)} họ, K = {K}, S = {cfg["shards"]}, cấu hình `{cfg["train_config"]}`. '
          'Calibration; ngưỡng Youden chọn trên validation cho từng trạng thái, trừ khi ghi "ngưỡng 0".\n',
          '## Kiểm tra\n', '```json', json.dumps(checks, indent=1, ensure_ascii=False), '```\n',
          '## Đối chiếu mô hình sau xóa\n',
          md_table(['Chính sách', 'Số trạng thái được kiểm tra', 'Số trạng thái sai lệch', 'Ensemble cuối trùng bit',
                    'Trùng bit với Shard Full'],
                   [[LABEL[r['policy']], r['states'], r['failures'], f"{r['final_bit_exact']}/{r['chains']}",
                     '–' if r['batch_matches_shard_full'] is None else f"{r['batch_matches_shard_full']}/{r['chains']}"]
                    for r in exact_rows])]
    for col, title, d in (('cal_macro_f1', 'Macro-F1 sau yêu cầu cuối (ngưỡng Youden)', 4),
                          ('cal_fpr', 'FPR sau yêu cầu cuối (ngưỡng Youden)', 4),
                          ('cal_recall_attack', 'Recall attack sau yêu cầu cuối (ngưỡng Youden)', 4),
                          ('cal_macro_f1_t0', 'Macro-F1 ở ngưỡng 0', 4), ('cal_fpr_t0', 'FPR ở ngưỡng 0', 4)):
        md += [f'\n## {title}\n', md_table(['Họ'] + [LABEL[p] for p in QUALITY_MODELS + ('none',)],
               [[FAMILY[f]] + [pm(agg(f, p, col).mean(), sd(agg(f, p, col)), d) for p in QUALITY_MODELS + ('none',)]
                for f in families])]
    md += ['\n## Không phụ thuộc ngưỡng (trung bình)\n',
           md_table(['Họ', 'Mô hình', 'ROC-AUC', 'AP (normal)', 'AP (attack)', 'FPR @ recall 0,95', 'FPR @ recall 0,99'],
                    [[FAMILY[f], LABEL[p]] + [num(agg(f, p, c).mean(), 4) for c in FREE]
                     for f in families for p in QUALITY_MODELS + ('none',)])]
    md += ['\n## Chi phí dòng × vòng so với model đơn train lại sau mỗi yêu cầu (%)\n',
           md_table(['Họ'] + [LABEL[p] for p in ('shard_full', 'shard_fixed', 'utility_stop') + BATCHES],
                    [[FAMILY[f]] + [pm(r['mean'], r['sd'] if r['sd'] > 1e-12 else np.nan, 1)
                                    for p in ('shard_full', 'shard_fixed', 'utility_stop') + BATCHES
                                    for r in [costs[(costs.family == f) & (costs.policy == p)].iloc[0]]]
                     for f in families])]
    md += ['\n## Độ trễ chờ gom lô\n', md_table(['Chính sách', 'Trung bình', 'Lớn nhất'],
           [[LABEL[p], num(lat.loc[p, 'mean'], 2), num(lat.loc[p, 'max'], 2)] for p in BATCHES])]
    md += ['\n## Utility Stop\n', md_table(['Họ', 'Số vòng pha 1 TB / yêu cầu', 'Vòng dự phòng TB / chuỗi',
                                            f'Số bước kết thúc chưa đạt ok() (tổng {n} seed)'],
           [[FAMILY[r['family']], num(r['phase1_rounds_mean'], 2), num(r['fallback_rounds_per_chain'], 1),
             r['condition_unmet_steps']] for r in us_rows])]
    md += [f'\n## Chênh lệch ghép cặp (KTC bootstrap 95 % theo seed; Gộp = {n*len(families)} chuỗi)\n',
           md_table(['Ứng viên − tham chiếu', 'Họ', 'Chỉ số', 'Trung bình', 'KTC 95 %', '+ / 0 / −'],
                    [[f"{LABEL[r.candidate]} − {LABEL[r.reference]}", FAMILY.get(r.family, 'Gộp'), r.metric,
                      num(r['mean'], 4, sign=True), f'[{num(r.ci_low, 4, sign=True)}; {num(r.ci_high, 4, sign=True)}]',
                      f'{r.positive}/{r.zero}/{r.negative}'] for _, r in diffs.iterrows()])]
    if len(paired):
        md += ['\n## Ghép cặp với v3 (cùng seed, cùng chuỗi)\n',
               md_table(['Họ', 'Mô hình', 'F1 z-score, ngưỡng 0', 'FPR z-score, ngưỡng 0', 'Recall z-score, ngưỡng 0',
                         'F1 log1p, ngưỡng 0', 'FPR log1p, ngưỡng 0', 'F1 log1p, Youden', 'FPR log1p, Youden',
                         'Recall log1p, Youden'],
                        [[FAMILY[r.family], LABEL[r.policy], num(r.zscore_f1_t0, 4), num(r.zscore_fpr_t0, 4),
                          num(r.zscore_recall_t0, 4), num(r.log1p_f1_t0, 4), num(r.log1p_fpr_t0, 4), num(r.log1p_f1, 4),
                          num(r.log1p_fpr, 4), num(r.log1p_recall, 4)] for _, r in paired.iterrows()])]
    (run/'tables.md').write_text('\n'.join(md) + '\n', encoding='utf-8')

    # ---------------- LaTeX (format of chapter 4) ----------------
    tex = ['% Sinh bởi scripts/fu_v3_log1p/make_tables.py; nguồn: results/fu_v3_log1p (docs/fu_v3_log1p_plan.md).',
           '% Dữ liệu log1p, ngưỡng Youden chọn trên validation cho từng trạng thái; chỉ số trên calibration.', '']
    pre = ('\\begin{table}[H]\n    \\centering\n    \\small\n    \\setstretch{1.0}\n    \\setlength{\\tabcolsep}{4pt}\n'
           '    \\renewcommand{\\arraystretch}{1.25}\n')
    tex += [pre + '    \\caption{Thống kê đối chiếu trạng thái mô hình sau xử lý yêu cầu xóa}\n    \\label{tab:fu-exactness}\n'
            '    \\begin{tabularx}{\\textwidth}{@{}l *{3}{>{\\centering\\arraybackslash}X}@{}}\n        \\toprule\n'
            '        Chính sách & Số trạng thái được kiểm tra & Số trạng thái sai lệch dữ liệu & Ensemble cuối trùng bit với retrain \\\\\n'
            '        \\midrule\n' + ''.join(f"        {LABEL[r['policy']]} & {r['states']} & {r['failures']} & "
                                          f"{r['final_bit_exact']}/{r['chains']} \\\\\n" for r in exact_rows) +
            '        \\bottomrule\n    \\end{tabularx}\n\\end{table}\n']
    sd_note = ('Mỗi ô là trung bình $\\pm$ độ lệch chuẩn mẫu trên ' + str(n) + ' seed; độ lệch chuẩn dùng mẫu số $n-1$. '
               'Ngưỡng của từng mô hình được chọn trên validation theo quy tắc Youden.')
    for col, label, title in (('cal_macro_f1', 'tab:fu-f1', 'Macro-F1'), ('cal_fpr', 'tab:fu-fpr', 'FPR')):
        tex += [pre + f'    \\caption{{{title} trên tập calibration sau yêu cầu thứ {K} ($S={cfg["shards"]}$)}}\n'
                f'    \\label{{{label}}}\n'
                '    \\begin{tabularx}{\\textwidth}{@{}l *{4}{>{\\centering\\arraybackslash}X}@{}}\n        \\toprule\n'
                '        Kịch bản & Model đơn & Shard Full & Shard Fixed & Utility Stop \\\\\n        \\midrule\n' +
                '        \\addlinespace\n'.join(
                    f"        {FAMILY[f]} & " + ' & '.join(pm(agg(f, p, col).mean(), sd(agg(f, p, col)), 4, True)
                                                    for p in QUALITY_MODELS) + ' \\\\\n' for f in families) +
                '        \\bottomrule\n    \\end{tabularx}\n' + note(sd_note) + '\\end{table}\n']
    tex += [pre + f'    \\caption{{Chỉ số không phụ thuộc ngưỡng trên tập calibration sau yêu cầu thứ {K} ($S={cfg["shards"]}$)}}\n'
            '    \\label{tab:fu-threshold-free}\n'
            '    \\begin{tabularx}{\\textwidth}{@{}l l *{3}{>{\\centering\\arraybackslash}X}@{}}\n        \\toprule\n'
            '        Kịch bản & Mô hình & ROC-AUC & AP (normal) & FPR tại recall 0,95 \\\\\n        \\midrule\n' +
            '        \\midrule\n'.join(''.join(
                f"        {FAMILY[f] if i == 0 else ''} & {LABEL[p]} & " +
                ' & '.join(f'${num(agg(f, p, c).mean(), 4, True)}$' for c in ('cal_roc_auc', 'cal_ap_normal',
                                                                            'cal_fpr_at_recall_95')) + ' \\\\\n'
                for i, p in enumerate(QUALITY_MODELS)) for f in families) +
            '        \\bottomrule\n    \\end{tabularx}\n' +
            note('Trung bình trên ' + str(n) + ' seed. AP (normal) coi lớp normal là lớp dương. FPR tại recall 0,95 dùng ngưỡng '
                        'lớn nhất còn đạt recall attack 0,95 trên calibration, chỉ để mô tả đường ROC, không phải ngưỡng vận hành.')
            + '\\end{table}\n']
    cost_cols = ('shard_full', 'shard_fixed', 'utility_stop') + BATCHES
    tex += [pre + '    \\caption{Chi phí dòng--vòng của cả chuỗi so với model đơn huấn luyện lại sau mỗi yêu cầu '
            f'($S={cfg["shards"]}$, \\%)}}\n    \\label{{tab:fu-cost}}\n'
            '    \\begin{tabularx}{\\textwidth}{@{}l *{5}{>{\\centering\\arraybackslash}X}@{}}\n        \\toprule\n'
            '        Kịch bản & ' + ' & '.join(LABEL[p] for p in cost_cols) + ' \\\\\n        \\midrule\n' +
            '        \\addlinespace\n'.join(
                f"        {FAMILY[f]} & " + ' & '.join(
                    pm(r['mean'], r['sd'] if r['sd'] > 1e-12 else np.nan, 1, True)
                    for p in cost_cols for r in [costs[(costs.family == f) & (costs.policy == p)].iloc[0]]) + ' \\\\\n'
                for f in families) +
            '        \\bottomrule\n    \\end{tabularx}\n' +
            note('Utility Stop được báo cáo bằng trung bình $\\pm$ độ lệch chuẩn trên ' + str(n) + ' seed. Bốn chính sách còn lại '
                        'có cùng chi phí dòng--vòng ở mọi seed. Mốc model đơn tương ứng 100\\%.') + '\\end{table}\n']
    tex += [pre + '    \\caption{Độ trễ chờ gom lô theo thời gian mô phỏng của chuỗi}\n    \\label{tab:fu-delay}\n'
            '    \\begin{tabularx}{\\textwidth}{@{}l *{2}{>{\\centering\\arraybackslash}X}@{}}\n        \\toprule\n'
            '        Chính sách & Độ trễ trung bình & Độ trễ lớn nhất \\\\\n        \\midrule\n' +
            ''.join(f'        {LABEL[p]} & $0{{,}}00$ & $0{{,}}00$ \\\\\n' for p in ('shard_full', 'shard_fixed', 'utility_stop')) +
            ''.join(f"        {LABEL[p]} & ${num(lat.loc[p, 'mean'], 2, True)}$ & ${num(lat.loc[p, 'max'], 2, True)}$ \\\\\n"
                    for p in BATCHES) + '        \\bottomrule\n    \\end{tabularx}\n\\end{table}\n']
    if len(paired):
        tex += [pre + '    \\caption{So sánh ghép cặp giữa tiền xử lý z-score (ngưỡng mặc định) và log1p, '
                f'cùng seed và cùng chuỗi yêu cầu, sau yêu cầu thứ {K}}}\n    \\label{{tab:fu-zscore-log1p}}\n'
                '    \\begin{tabularx}{\\textwidth}{@{}l l *{4}{>{\\centering\\arraybackslash}X}@{}}\n        \\toprule\n'
                '        Kịch bản & Mô hình & FPR z-score, ngưỡng 0 & FPR log1p, ngưỡng 0 & FPR log1p, Youden & '
                'Recall log1p, Youden \\\\\n        \\midrule\n' +
                '        \\midrule\n'.join(''.join(
                    f"        {FAMILY[f] if i == 0 else ''} & {LABEL[r.policy]} & ${num(r.zscore_fpr_t0, 4, True)}$ & "
                    f"${num(r.log1p_fpr_t0, 4, True)}$ & ${num(r.log1p_fpr, 4, True)}$ & ${num(r.log1p_recall, 4, True)}$ \\\\\n"
                    for i, (_, r) in enumerate(paired[(paired.family == f) & paired.policy.isin(QUALITY_MODELS)].iterrows()))
                    for f in families) +
                '        \\bottomrule\n    \\end{tabularx}\n' +
                note('Trung bình trên ' + str(n) + ' seed. Cột z-score lấy từ lần chạy trước trên dữ liệu chỉ chuẩn hóa z-score, '
                            'cùng seed huấn luyện, cùng phân chia client và cùng chuỗi yêu cầu.') + '\\end{table}\n']
    (run/'chapter4_fu.tex').write_text('\n'.join(tex), encoding='utf-8')
    print(json.dumps(checks, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

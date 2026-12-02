"""Figures of the unlearning process, from runs that already exist (no new training).

    python scripts/figures/plot_unlearning.py       # writes docs/figures/unlearn_*.{png,svg,csv}

1. unlearn_cost_cumulative: processing time summed over the 12 deletion requests of a stream.
   - Compares retraining the 4-shard ensemble from scratch, shard_full and shard_fixed.
   - Mean over the 20 units of the FU table (results/fu_table), with a 10-90 % band.
2. unlearn_quality_stream: macro-F1 and FPR of the ensemble before deletion (0) and after each request.
   - Same models, mean over the 20 units, calibration split.
   - shard_full is bit-exact with retrain, so their lines coincide.
3. unlearn_dose: how much deletion it takes to change the model (results/fu_dose, 5 seeds, exploratory).
   - Left: agreement of predictions with the original model, for random deletion of 0-50 % of the train split,
     against the seed-noise band.
   - Right: recall of an attack type before and after deleting every training row of that type.
     Recall is read on calibration, or on validation when calibration has fewer than 100 rows of the type, as in
     results/fu_dose/summary.md.

The test split is not used here: the FU table opened it once, and figures stay on calibration / validation.
Colors: slots 1-2 of the dataviz reference palette as in plot_process.py; the reference model (retrain, original) is
neutral grey.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

OUT = ROOT/'docs/figures'
FU = ROOT/'results/fu_table/units'
DOSE = ROOT/'results/fu_dose'
DPI = 200
SURFACE, INK, INK2, MUTED = '#fcfcfb', '#0b0b0b', '#52514e', '#898781'
GRID, BASELINE, REF = '#e1e0d9', '#c3c2b7', '#9a9890'
FULL, FIXED = '#2a78d6', '#eb6834'          # categorical slots 1, 2
FONT = ['Segoe UI', 'DejaVu Sans']
MODELS = (('retrain', 'Retrain từ đầu (chuẩn)', REF), ('shard_full', 'shard_full', FULL),
          ('shard_fixed', 'shard_fixed', FIXED))


def vn(x, digits=1):
    return f'{x:.{digits}f}'.replace('.', ',')


def style_axes(ax, ygrid=True):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.tick_params(axis='both', length=0, colors=INK2, labelsize=8.5)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=.6, zorder=0)
        ax.set_axisbelow(True)


def header(fig, title, subtitle, x=0.08):
    fig.text(x, 0.93, title, fontsize=12.5, color=INK, fontweight='semibold')
    fig.text(x, 0.875, subtitle, fontsize=8.5, color=INK2)


def end_labels(ax, ends, x, span, sep=0.07):
    """Direct labels at the line ends, pushed apart when closer than sep * span."""
    ends = sorted(ends)
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i-1][0] < sep*span:
            ends[i][0] = ends[i-1][0] + sep*span
    for y, label in ends:
        ax.text(x, y, label, va='center', ha='left', fontsize=8.5, color=INK2)


def cost():
    t = pd.concat(pd.read_csv(f) for f in sorted(FU.glob('*/timing.csv')))
    t = t[t.model.isin([m for m, _, _ in MODELS])].sort_values(['seed', 'family', 'model', 'request'])
    t['cumulative'] = t.groupby(['seed', 'family', 'model']).seconds.cumsum()
    agg = t.groupby(['model', 'request']).cumulative.agg(mean='mean', lo=lambda s: s.quantile(.1),
                                                         hi=lambda s: s.quantile(.9)).reset_index()
    units = t.groupby(['seed', 'family']).ngroups
    fig = plt.figure(figsize=(8.5, 4.6), dpi=DPI, facecolor=SURFACE)
    ax = fig.add_axes([0.08, 0.13, 0.7, 0.67])
    style_axes(ax)
    ends = []
    for model, label, color in MODELS:
        s = agg[agg.model == model]
        ax.fill_between(s.request, s.lo, s.hi, color=color, alpha=.14, lw=0, zorder=2)
        ax.plot(s.request, s['mean'], marker='o', color=color, lw=2, ms=5, mec=SURFACE, mew=1.1, zorder=3,
                ls=(0, (4, 2)) if model == 'retrain' else '-')
        last = s.iloc[-1]
        ends.append([last['mean'], f'{label}: {vn(last["mean"], 0)} s'])
    ymax = agg.hi.max()*1.05
    ax.set_ylim(0, ymax)
    ax.set_xlim(0.6, 12.3)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel('Số yêu cầu xóa đã xử lý', fontsize=9, color=INK2)
    ax.set_ylabel('Thời gian xử lý cộng dồn (s)', fontsize=9, color=INK2)
    end_labels(ax, ends, 12.45, ymax)
    header(fig, 'Chi phí unlearn cộng dồn qua một chuỗi 12 yêu cầu xóa',
           f'Trung bình {units} đơn vị của bảng FU (dải: 10–90 % các đơn vị); mỗi yêu cầu xóa dữ liệu của một client, '
           'chỉ chạm một shard. Retrain = train lại cả 4 shard')
    fig.legend([Line2D([], [], color=c, lw=2, marker='o', ms=5, mec=SURFACE, ls=(0, (4, 2)) if m == 'retrain' else '-')
                for m, _, c in MODELS], [l for _, l, _ in MODELS], loc='upper left', bbox_to_anchor=(0.075, 0.86),
               ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=2.2, columnspacing=1.6)
    return fig, agg


def quality():
    curve = pd.concat(pd.read_csv(f) for f in sorted(FU.glob('*/curve.csv')))
    curve = curve[curve.split == 'calibration']
    models = pd.concat(pd.read_csv(f) for f in sorted(FU.glob('*/models.csv')))
    original = models[(models.model == 'original') & (models.split == 'calibration')].drop_duplicates(['seed', 'family'])
    start = pd.concat([original.assign(model=m, request=0) for m, _, _ in MODELS])
    cols = ['seed', 'family', 'model', 'request', 'macro_f1', 'fpr']
    both = pd.concat([start[cols], curve[cols]])
    agg = both.groupby(['model', 'request'])[['macro_f1', 'fpr']].mean().reset_index()
    fig = plt.figure(figsize=(10, 4.4), dpi=DPI, facecolor=SURFACE)
    axes = [fig.add_axes([0.07, 0.14, 0.33, 0.58]), fig.add_axes([0.55, 0.14, 0.33, 0.58])]
    for ax, col, title, fmt in ((axes[0], 'macro_f1', 'Macro-F1 (calibration)', lambda v: vn(v, 3)),
                                (axes[1], 'fpr', 'FPR (calibration)', lambda v: vn(100*v, 1) + ' %')):
        style_axes(ax)
        ends = []
        for model, label, color in MODELS:
            s = agg[agg.model == model]
            if model == 'retrain':      # wide pale line underneath: shard_full lies exactly on it
                ax.plot(s.request, s[col], color=color, lw=6, alpha=.45, solid_capstyle='round', zorder=2)
                continue
            ax.plot(s.request, s[col], '-o', color=color, lw=2, ms=4.5, mec=SURFACE, mew=1, zorder=3)
            ends.append([s[col].iloc[-1], 'shard_full = retrain' if model == 'shard_full' else label])
        lo, hi = agg[col].min(), agg[col].max()
        pad = (hi - lo)*.15
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_yticks(ax.get_yticks())
        ax.set_yticklabels([fmt(v) for v in ax.get_yticks()])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(-0.4, 12.3)
        ax.set_xticks(range(0, 13))
        ax.set_xticklabels(['gốc'] + [str(i) for i in range(1, 13)])
        ax.set_xlabel('Sau yêu cầu xóa thứ', fontsize=9, color=INK2)
        ax.set_title(title, loc='left', fontsize=9.5, color=INK, pad=6)
        end_labels(ax, ends, 12.45, hi - lo + 2*pad, sep=.09)
    header(fig, 'Chất lượng ensemble qua chuỗi 12 yêu cầu xóa',
           'Trung bình 20 đơn vị của bảng FU. shard_full trùng từng bit với retrain nên hai đường trùng nhau; '
           'shard_fixed train thiếu vòng nên lệch dần', x=0.07)
    handles = [Line2D([], [], color=REF, lw=6, alpha=.45),
               Line2D([], [], color=FULL, lw=2, marker='o', ms=4.5, mec=SURFACE),
               Line2D([], [], color=FIXED, lw=2, marker='o', ms=4.5, mec=SURFACE)]
    fig.legend(handles, ['Retrain từ đầu (chuẩn)', 'shard_full (20 vòng)', 'shard_fixed (10 vòng)'], loc='upper left',
               bbox_to_anchor=(0.065, 0.86), ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=2.2,
               columnspacing=1.6)
    return fig, agg


def dose():
    d = pd.read_csv(DOSE/'conditions_all.csv')
    rnd = d[d.kind.isin(['noise', 'random'])].groupby('condition').agg(
        pct=('deleted_pct', 'mean'), agree=('agree_cal', 'mean'), lo=('agree_cal', 'min'), hi=('agree_cal', 'max'))
    rnd = rnd.sort_values('pct').reset_index()
    noise = rnd[rnd.condition == 'noise'].iloc[0]
    ty = pd.read_csv(DOSE/'types_all.csv')
    rows = []
    for t in sorted(ty.type.unique()):
        own = ty[(ty.condition == f'type_{t}') & (ty.type == t)]
        split = 'calibration' if own[own.split == 'calibration'].rows.mean() >= 100 else 'validation'
        own = own[own.split == split]
        nz = ty[(ty.condition == 'noise') & (ty.type == t) & (ty.split == split)]
        deleted = d[d.condition == f'type_{t}']
        rows.append(dict(type=t, split=split, eval_rows=own.rows.mean(), before=own.recall_original.mean(),
                         after=own.recall.mean(), noise=(nz.recall - nz.recall_original).abs().max(),
                         deleted_rows=deleted.deleted_rows.mean(), deleted_pct=deleted.deleted_pct.mean()))
    types = pd.DataFrame(rows)
    shown = types[types.before > 0].assign(drop=lambda x: x.before - x.after).sort_values('drop')
    fig = plt.figure(figsize=(10, 4.9), dpi=DPI, facecolor=SURFACE)
    a = fig.add_axes([0.07, 0.13, 0.36, 0.6])
    b = fig.add_axes([0.6, 0.13, 0.36, 0.6])
    style_axes(a)
    x = np.arange(len(rnd))
    a.axhspan(noise.lo*100, noise.hi*100, color=REF, alpha=.22, lw=0, zorder=1)
    a.text(len(rnd) - 0.6, noise.hi*100 + .03, 'dải nhiễu (chỉ đổi seed)', ha='right', va='bottom', fontsize=8,
           color=INK2)
    a.vlines(x, rnd.lo*100, rnd.hi*100, color=FULL, lw=1.4, zorder=2)
    a.plot(x, rnd.agree*100, 'o', color=FULL, ms=6, mec=SURFACE, mew=1.2, zorder=3)
    a.set_xticks(x)
    a.set_xticklabels(['0 %\n(nhiễu)' if c == 'noise' else f'{int(round(p))} %' for c, p in zip(rnd.condition, rnd.pct)])
    a.set_xlim(-0.5, len(rnd) - 0.5)
    a.set_ylim(98.2, 100)
    a.set_yticks([98.5, 99, 99.5, 100])
    a.set_yticklabels([vn(v, 1) + ' %' for v in [98.5, 99, 99.5, 100]])
    a.set_xlabel('Xóa ngẫu nhiên (% tập train)', fontsize=9, color=INK2)
    a.set_title('Trùng dự đoán với model gốc (calibration)', loc='left', fontsize=9.5, color=INK, pad=6)
    style_axes(b, ygrid=False)
    b.xaxis.grid(True, color=GRID, linewidth=.6, zorder=0)
    b.set_axisbelow(True)
    y = np.arange(len(shown))
    b.hlines(y, shown.after, shown.before, color=BASELINE, lw=1.6, zorder=2)
    b.plot(shown.before, y, 'o', color=REF, ms=6.5, mec=SURFACE, mew=1.2, zorder=3)
    b.plot(shown.after, y, 'o', color=FIXED, ms=6.5, mec=SURFACE, mew=1.2, zorder=3)
    b.set_yticks(y)
    b.set_yticklabels([f'{r.type}{"*" if r.split == "validation" else ""}  '
                       f'({vn(r.deleted_pct, 2) if r.deleted_pct < 1 else vn(r.deleted_pct, 0)} %)'
                       for r in shown.itertuples()])
    b.set_xlim(0.2, 1.02)
    b.set_xticks([.2, .4, .6, .8, 1.])
    b.set_xticklabels(['20 %', '40 %', '60 %', '80 %', '100 %'])
    for r, yi in zip(shown.itertuples(), y):
        if r.drop >= .02:
            b.text(r.after - .02, yi, f'−{vn(100*r.drop, 0)} điểm', ha='right', va='center', fontsize=8, color=INK)
    b.set_xlabel('Recall của chính loại bị xóa', fontsize=9, color=INK2)
    b.set_title('Xóa trọn một loại tấn công (trong ngoặc: % train bị xóa)', loc='left', fontsize=9.5, color=INK, pad=6)
    header(fig, 'Xóa bao nhiêu thì model đổi hành vi', '5 seed, thí nghiệm khám phá. Model sau khi xóa là model train '
           'lại từ đầu, đúng model mà unlearn chính xác tạo ra. Ransomware không vẽ vì recall gốc bằng 0', x=0.07)
    fig.text(0.96, 0.015, '* đọc trên 34 dòng validation (calibration có ít hơn 100 dòng)', ha='right', fontsize=8,
             color=MUTED)
    fig.legend([Line2D([], [], marker='o', ls='', color=FULL, ms=6, mec=SURFACE),
                Line2D([], [], marker='o', ls='', color=REF, ms=6.5, mec=SURFACE),
                Line2D([], [], marker='o', ls='', color=FIXED, ms=6.5, mec=SURFACE)],
               ['Trung bình [nhỏ nhất; lớn nhất] qua 5 seed', 'Recall trước khi xóa', 'Recall sau khi xóa'],
               loc='upper left', bbox_to_anchor=(0.065, 0.86), ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2,
               handlelength=1.2, columnspacing=1.6)
    return fig, rnd, types


def main():
    plt.rcParams['font.family'] = FONT
    OUT.mkdir(parents=True, exist_ok=True)
    fig, agg = cost()
    fig.savefig(OUT/'unlearn_cost_cumulative.png', dpi=DPI, facecolor=SURFACE)
    fig.savefig(OUT/'unlearn_cost_cumulative.svg', facecolor=SURFACE)
    agg.to_csv(OUT/'unlearn_cost_cumulative.csv', index=False)
    fig, agg = quality()
    fig.savefig(OUT/'unlearn_quality_stream.png', dpi=DPI, facecolor=SURFACE)
    fig.savefig(OUT/'unlearn_quality_stream.svg', facecolor=SURFACE)
    agg.to_csv(OUT/'unlearn_quality_stream.csv', index=False)
    fig, rnd, types = dose()
    fig.savefig(OUT/'unlearn_dose.png', dpi=DPI, facecolor=SURFACE)
    fig.savefig(OUT/'unlearn_dose.svg', facecolor=SURFACE)
    rnd.to_csv(OUT/'unlearn_dose_random.csv', index=False)
    types.to_csv(OUT/'unlearn_dose_types.csv', index=False)
    plt.close('all')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()

"""Process figures of the DT orchestration runs (C1/C2 and the concentrated extension).

    python scripts/figures/plot_process.py          # writes docs/figures/process_*.{png,svg,csv}

1. process_timeline_<family>: one block seen as a timeline, one panel per arm (dt_queue, edf, immediate, window).
   - Every retrain is a bar on its shard's row, from start to model ready, coloured by policy (full / fixed).
   - Every request is a marker at its arrival: a dot is a joint success (on time and within the pooled budget),
     an x is a failure.
   - Time is in units of the block's F.
   - The block is fixed in advance, not chosen on its outcome: first seed, load 0.5 F, no stress. It is an
     illustration of one block, not evidence.
2. process_twin_calibration: dt_queue's twin over the events of a block, pooled over blocks, by event index (10+
   pooled):
   - the share of retrains whose measured service time stayed under the forecast upper bound (target about 90 %,
     the q90 margin);
   - the median margin factor.

Colors: slots 1-2 of the dataviz reference palette as in plot_data_distribution.py, validated on this surface with its
validate_palette.js (light mode, all checks pass). Failures also differ by marker shape, never by color alone.
Shards are numbered as in the code (0-3); set SHARD_BASE = 1 to number them 1-4.
"""
import json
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
from matplotlib.patches import Rectangle

OUT = ROOT/'docs/figures'
DPI = 200
SURFACE, INK, INK2, MUTED = '#fcfcfb', '#0b0b0b', '#52514e', '#898781'
GRID, BASELINE = '#e1e0d9', '#c3c2b7'
FULL, FIXED = '#2a78d6', '#eb6834'          # categorical slots 1, 2
SERIES = ('#2a78d6', '#eb6834')
CRITICAL = '#dc3c3d'                         # status: critical (paired with the x shape)
FONT = ['Segoe UI', 'DejaVu Sans']
SHARD_BASE = 0
ARMS = (('dt_queue', 'dt_queue (đề xuất)'), ('edf', 'edf'), ('immediate', 'immediate'), ('window', 'window (kiểu SISA)'))
BLOCKS = (('spread', ROOT/'results/dt_orchestration/r0_spread_load0.5_none'),
          ('concentrated', ROOT/'results/dt_concentrated/r0_concentrated_load0.5_none'))


def vn(x, digits=1):
    return f'{x:.{digits}f}'.replace('.', ',')


def events(block, arm):
    return [json.loads(line) for line in (block/arm/'events.jsonl').read_text(encoding='utf-8').splitlines()]


def request_rows(block, arm):
    rows = []
    for e in events(block, arm):
        within = not e['round_over_budget']
        for step, arrival, latency in zip(e['steps'], e['arrivals'], e['latency_seconds']):
            ontime = latency <= e['deadline_seconds']
            rows.append(dict(arm=arm, event=e['event'], shard=e['shard'], policy=e['policy'], step=step,
                             arrival=arrival, started=e['started_seconds'], ready=e['model_ready_seconds'],
                             latency=latency, deadline=e['deadline_seconds'], ontime=ontime, within=within,
                             success=ontime and within))
    return rows


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(BASELINE)
    ax.tick_params(axis='both', length=0, colors=INK2, labelsize=8.5)


def timeline(family, block):
    summary = pd.read_csv(block.parent/'summary.csv')
    rows = pd.DataFrame([r for arm, _ in ARMS for r in request_rows(block, arm)])
    F = rows.deadline.iloc[0]/1.5
    for arm, _ in ARMS:          # the per-request rule must reproduce the run's own count
        expected = summary[(summary.block == block.name) & (summary.predictor == arm)].joint_success_requests.iloc[0]
        assert rows[rows.arm == arm].success.sum() == expected, (arm, expected)
    shards = sorted(rows.shard.unique())
    xmax = rows.ready.max()/F + 0.3
    header, footer, gap = 1.45, 0.7, 0.5                     # inches
    panel = 0.3 + 0.36*len(shards)
    height = header + footer + len(ARMS)*panel + (len(ARMS) - 1)*gap
    fig = plt.figure(figsize=(10, height), dpi=DPI, facecolor=SURFACE)
    gs = fig.add_gridspec(len(ARMS), 1, left=0.13, right=0.98, top=1 - header/height, bottom=footer/height,
                          hspace=gap/panel)
    for k, (arm, label) in enumerate(ARMS):
        ax = fig.add_subplot(gs[k])
        style_axes(ax)
        part = rows[rows.arm == arm]
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.55, len(shards) - 0.15)
        ax.set_yticks(range(len(shards)))
        ax.set_yticklabels([f'Shard {s + SHARD_BASE}' for s in shards])
        ax.invert_yaxis()
        for x in range(1, int(xmax) + 1):
            ax.axvline(x, color=GRID, linewidth=.6, zorder=0)
        for _, e in part.drop_duplicates('event').iterrows():
            y = shards.index(e.shard)
            ax.add_patch(Rectangle((e.started/F, y - .2), (e.ready - e.started)/F, .4, zorder=3,
                                   facecolor=FULL if e.policy == 'shard_full' else FIXED, edgecolor=SURFACE, linewidth=1.2))
        for _, r in part.iterrows():
            y = shards.index(r.shard) - .38
            if r.success:
                ax.plot(r.arrival/F, y, 'o', ms=4.2, color=INK, zorder=4)
            else:
                ax.plot(r.arrival/F, y, 'x', ms=5.2, mew=1.5, color=CRITICAL, zorder=4)
        ok = int(part.success.sum())
        ax.set_title(f'{label}  ·  thành công {ok}/{len(part)}', loc='left', fontsize=9.5, color=INK, pad=4,
                     fontweight='semibold' if arm == 'dt_queue' else 'normal')
        if k < len(ARMS) - 1:
            ax.set_xticklabels([])
    ax.set_xlabel('Thời gian từ lúc bắt đầu chuỗi (đơn vị F)', fontsize=9, color=INK2)
    fig.text(0.13, 1 - 0.3/fig.get_figheight(), f'Dòng thời gian điều phối của một block: họ {family}', fontsize=12.5,
             color=INK, fontweight='semibold')
    fig.text(0.13, 1 - 0.52/fig.get_figheight(),
             f'Seed đầu, tải 0,5 F, không stress; 12 yêu cầu; F = {vn(F, 2)} s; hạn D = 1,5 F, ngân sách B = 0,75 F mỗi yêu cầu',
             fontsize=8.5, color=INK2)
    handles = [Rectangle((0, 0), 1, 1, facecolor=FULL), Rectangle((0, 0), 1, 1, facecolor=FIXED),
               Line2D([], [], marker='o', ls='', ms=4.2, color=INK),
               Line2D([], [], marker='x', ls='', ms=5.2, mew=1.5, color=CRITICAL)]
    fig.legend(handles, ['Train lại full (20 vòng)', 'Train lại fixed (10 vòng)', 'Yêu cầu đến, thành công',
                         'Yêu cầu đến, thất bại (trễ hạn hoặc vượt ngân sách)'],
               loc='upper left', bbox_to_anchor=(0.125, 1 - 0.68/fig.get_figheight()), ncol=4, frameon=False,
               fontsize=8.5, labelcolor=INK2, handlelength=1.2, columnspacing=1.4)
    return fig, rows.assign(F=F, time_unit='seconds')


def calibration():
    rows = []
    for name, root, fams in (('C1/C2 (spread + proportional, 54 block)', ROOT/'results/dt_orchestration',
                              ('spread', 'proportional')),
                             ('concentrated (27 block)', ROOT/'results/dt_concentrated', ('concentrated',))):
        for block in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith('r')):
            if block.name.split('_')[1] not in fams:
                continue
            for e in events(block, 'dt_queue'):
                fd = e['forecast_details']
                rows.append(dict(series=name, block=block.name, event=e['event'], index=min(e['event'], 10),
                                 service=e['service_seconds'], upper=fd['service_upper'], margin=fd['margin'],
                                 covered=e['service_seconds'] <= fd['service_upper']))
    df = pd.DataFrame(rows)
    agg = df.groupby(['series', 'index']).agg(n=('covered', 'size'), covered=('covered', 'mean'),
                                              margin=('margin', 'median')).reset_index()
    fig = plt.figure(figsize=(10, 4.3), dpi=DPI, facecolor=SURFACE)
    axes = [fig.add_axes([0.07, 0.15, 0.36, 0.58]), fig.add_axes([0.56, 0.15, 0.36, 0.58])]
    names = list(dict.fromkeys(df.series))
    panels = ((axes[0], 'covered', 'Tỉ lệ lần train có thời gian thực tế ≤ cận trên dự báo', (0.3, 1.04),
               [.4, .6, .8, .9, 1.], lambda v: f'{int(round(100*v))} %'),
              (axes[1], 'margin', 'Hệ số biên an toàn (trung vị)', (0.98, 1.5), [1., 1.1, 1.2, 1.3, 1.4, 1.5],
               lambda v: vn(v, 1)))
    for ax, col, title, ylim, ticks, fmt in panels:
        style_axes(ax)
        ax.yaxis.grid(True, color=GRID, linewidth=.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_yticklabels([fmt(t) for t in ticks])
        ends = []
        for name, color in zip(names, SERIES):
            s = agg[agg.series == name]
            ax.plot(s['index'], s[col], '-o', color=color, lw=2, ms=5.5, mec=SURFACE, mew=1.2, zorder=3)
            ends.append([s[col].iloc[-1], name.split(' (')[0]])
        ends.sort()
        sep = 0.07*(ylim[1] - ylim[0])                       # keep end labels apart
        if ends[1][0] - ends[0][0] < sep:
            mid = (ends[0][0] + ends[1][0])/2
            ends[0][0], ends[1][0] = mid - sep/2, mid + sep/2
        for y, label in ends:
            ax.text(10.35, y, label, va='center', ha='left', fontsize=8.5, color=INK2)
        ax.set_xlim(0.6, 10.3)
        ax.set_xticks(range(1, 11))
        ax.set_xticklabels([str(i) for i in range(1, 10)] + ['10+'])
        ax.set_xlabel('Lần train thứ mấy trong block', fontsize=9, color=INK2)
        ax.set_title(title, loc='left', fontsize=9.5, color=INK, pad=6)
    axes[0].axhline(.9, color=INK2, lw=.8, ls=(0, (3, 2)), zorder=2)
    axes[0].text(0.7, .915, 'mục tiêu của biên q90', fontsize=8, color=INK2)
    fig.text(0.07, 0.93, 'Twin tự hiệu chỉnh trong lúc chạy (controller dt_queue)', fontsize=12.5, color=INK,
             fontweight='semibold')
    fig.text(0.07, 0.875, 'Gộp mọi block theo thứ tự lần train; từ lần 10 trở đi gộp chung. Số lần train ở mỗi điểm giảm dần '
             'vì chuỗi gom lô khác nhau', fontsize=8.5, color=INK2)
    handles = [Line2D([], [], color=c, lw=2, marker='o', ms=5.5, mec=SURFACE) for c in SERIES]
    fig.legend(handles, names, loc='upper left', bbox_to_anchor=(0.065, 0.86), ncol=2, frameon=False, fontsize=8.5,
               labelcolor=INK2, handlelength=2, columnspacing=1.6)
    return fig, agg, df


def main():
    plt.rcParams['font.family'] = FONT
    OUT.mkdir(parents=True, exist_ok=True)
    for family, block in BLOCKS:
        fig, rows = timeline(family, block)
        for ext in ('png', 'svg'):
            fig.savefig(OUT/f'process_timeline_{family}.{ext}', dpi=DPI, facecolor=SURFACE)
        rows.to_csv(OUT/f'process_timeline_{family}.csv', index=False)
        plt.close(fig)
    fig, agg, df = calibration()
    for ext in ('png', 'svg'):
        fig.savefig(OUT/f'process_twin_calibration.{ext}', dpi=DPI, facecolor=SURFACE)
    agg.to_csv(OUT/'process_twin_calibration.csv', index=False)
    plt.close(fig)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()

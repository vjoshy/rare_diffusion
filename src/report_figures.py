"""Main-text figures for E4 (step allocation), drawn from saved results. No captions in the images;
captions belong in the report.

  results/prob_alloc_main.png        paired error vs RK4 anchor, 4 schedules (uniform, quadratic, logvar,
                                     frozen probability grid), samplers x development cells, mean of 3 seeds
                                     with 95% CI; the shaded band marks the budgets used by the alpha decision
  results/prob_alloc_grids_main.png  where each of the 4 schedules puts its 16 nodes, against |P'(v)|

Usage: python -m src.report_figures
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
B, V = .35 ** 2, 16.
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SAMP_TITLE = {'euler': 'Euler', 'ddim': 'DDIM', 'dpm': 'DPM-Solver++(2M)'}


def frozen():
    f = json.loads((OUT / 'frozen_settings.json').read_text())
    return f['schedule_name'], f['alpha'], f['final_protocol']['steps']


def schedules():
    sc, a, _ = frozen()
    # categorical slots 1-4 in fixed order; line style + marker as secondary encoding
    return [('logvar', 'log-variance', '#257de0', '-', 'D'),
            (sc, f'probability, α = {a:g}', '#f47230', '-', 'o'),
            ('quadratic', 'quadratic', '#00b894', '--', 's'),
            ('uniform', 'uniform', '#f2a600', ':', '^')]


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)


def fig_main():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    runs = pd.read_csv(OUT / 'prob_alloc_runs.csv')
    _, _, dec_steps = frozen()
    cells = sorted(set(zip(runs.rare_weight, runs.separation)), key=lambda c: (c[1], c[0]))
    samps = ['euler', 'ddim', 'dpm']
    fig, axes = plt.subplots(len(samps), len(cells), figsize=(13, 8.2), sharex=True, squeeze=False)
    for i, samp in enumerate(samps):
        for j, (r, s) in enumerate(cells):
            ax = axes[i, j]; _style(ax)
            ax.axvspan(min(dec_steps) / 1.25, max(dec_steps) * 1.25, color='#f3f3f3', zorder=0, lw=0)
            ax.axhline(0, color=INK2, lw=.8)
            for sc, lab, col, ls, mk in schedules():
                d = runs[(runs.sampler == samp) & (runs.schedule == sc) & (runs.rare_weight == r) & (runs.separation == s)]
                g = d.groupby('nfe').agg(m=('paired_err', 'mean'), v=('paired_se', lambda x: np.sum(x ** 2)),
                                         n=('paired_se', 'size'))
                se = np.sqrt(g.v) / g.n
                ax.errorbar(g.index, g.m, yerr=1.96 * se, color=col, ls=ls, marker=mk, ms=4, lw=1.6,
                            elinewidth=1, capsize=0, label=lab, zorder=3)
            ax.set_xscale('log', base=2)
            ax.set_title(f'{SAMP_TITLE[samp]}  ·  r = {r:g}, s = {s:g}', fontsize=9, color=INK, loc='left')
            if j == 0:
                ax.set_ylabel('paired error\n(generated − RK4 anchor)', fontsize=8, color=INK2)
            if i == len(samps) - 1:
                ax.set_xlabel('score evaluations', fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, .97))
    path = OUT / 'prob_alloc_main.png'
    fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f'wrote {path}')


def fig_grids():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.prob_alloc_experiment import grid_for
    from src.prob_alloc import dP
    scheds = schedules()[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, s in zip(axes, [.8, 2.]):
        _style(ax); ax.grid(False)
        vv = np.geomspace(1e-3, V, 400)
        g = np.abs(dP(vv, .02, s, B))
        ax.fill_between(vv, 0, (len(scheds) - .4) * g / g.max(), color='#cce3fd', lw=0, zorder=0,
                        label="|P′(v)| (scaled)")
        for k, (sc, lab, col, _, _) in enumerate(scheds):
            nodes = grid_for(sc, 16, .02, s, B, V)
            ax.plot(nodes[nodes > 0], np.full((nodes > 0).sum(), k), '|', color=col, ms=14, mew=2, zorder=3)
        ax.set_xscale('log')
        ax.set_xlim(1e-3, V * 1.3)
        ax.set_yticks(range(len(scheds)), [x[1] for x in scheds], fontsize=8)
        ax.set_xlabel('noise variance v (log scale)', fontsize=8, color=INK2)
        ax.set_title(f'16 steps  ·  r = 0.02, s = {s:g}', fontsize=9, color=INK, loc='left')
    axes[1].legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    path = OUT / 'prob_alloc_grids_main.png'
    fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f'wrote {path}')


if __name__ == '__main__':
    fig_main()
    fig_grids()

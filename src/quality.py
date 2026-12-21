"""E5 -- Overall distribution quality against the REFERENCE sample. Development cases only.

The brief: "a sampler could hit the target rare frequency while distorting everything else".
Rare-region frequency is one number; these measures compare whole distributions.

Measures (generated endpoints, n = 5,000, vs the first 20,000 reference points; unbiased U-statistics)
  energy   energy distance  2E|X-Y| - E|X-X'| - E|Y-Y'|  (shape and location at every scale)
  mmd      MMD^2 with Gaussian kernel, bandwidth h = 0.35 = component sd (sensitive to component
           WIDTH, i.e. the under/over-contraction mechanism of E3)
Noise floor
  20 fresh exact samples of 5,000 points from the true mixture (own RNG), same reference subset:
  the distribution of each measure for a PERFECT sampler at this sample size. A run is
  'distinguishable from exact' if it exceeds the floor's 95th percentile. The RK4 anchor endpoints
  are scored too (sanity check: they should sit inside the floor).
Runs
  same as E4: 12 development cases x samplers {euler, ddim, dpm} x schedules {uniform, quadratic,
  logvar, prob, prob_a0.25, prob_a0.5, prob_a0.75} x N in {2..128}; same terminal points.
Analysis
  (1) floor and anchor check; (2) excess over the floor by sampler/schedule at N in 4..32;
  (3) frozen schedule vs logvar and vs quadratic: mean paired difference over the 144 decision
      cells, 95% CI from a bootstrap over the 12 cases; (4) trade-off: runs whose rare frequency is
      within 2 SE of exact P(0) but whose distance is above the floor.
This script only measures; it does not change the frozen alpha.

Outputs  results/quality_runs.csv, results/quality_vs_steps.png, results/quality_tradeoff.png
Usage    python -m src.quality [--workers 9] [--plots-only]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import argparse, csv, json, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from src.starter import rare_region
from src.sweep import load_case
from src.samplers import SAMPLERS, rk4_sample
from src.prob_alloc import P
from src.prob_alloc_experiment import grid_for, dev_cases, STEPS, SCHEDS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
N_REF = 20_000
N_NULL = 20
H = .35
CHUNK = 1000
DEC_STEPS = [4, 8, 16, 32]


# ---------------------------------------------------------------- U-statistics
def _sums(X, Y):
    """Sum over all pairs of |x-y| and exp(-|x-y|^2 / 2h^2)."""
    y2 = np.sum(Y * Y, 1)
    sd = sk = 0.
    for i in range(0, len(X), CHUNK):
        Xc = X[i:i + CHUNK]
        d2 = np.maximum(np.sum(Xc * Xc, 1)[:, None] + y2[None] - 2 * Xc @ Y.T, 0.)
        sd += np.sqrt(d2).sum()
        sk += np.exp(-d2 / (2 * H * H)).sum()
    return sd, sk


def self_terms(X):
    n = len(X)
    sd, sk = _sums(X, X)
    return sd / (n * (n - 1)), (sk - n) / (n * (n - 1))        # diagonal: distance 0, kernel 1


def distances(X, ref_self):
    """(energy distance, MMD^2) of X against the reference subset, both unbiased."""
    xd, xk = self_terms(X)
    cd, ck = _sums(X, REF)
    n, m = len(X), len(REF)
    cd, ck = cd / (n * m), ck / (n * m)
    return 2 * cd - xd - ref_self[0], xk + ref_self[1] - 2 * ck


REF = None


def run_case(c):
    global REF
    t0 = time.time()
    d = load_case(c)
    means, weights, b, V = d['means'], d['weights'], float(d['base_variance']), float(d['terminal_variance'])
    r, s = c['rare_weight'], c['separation']
    REF = d['reference'][:N_REF].astype(float)
    ref_self = self_terms(REF)
    T0 = d['terminal'].astype(float)
    M = len(T0)
    P0 = float(P(0., r, s, b))
    meta = {'case': c['name'], 'rare_weight': r, 'separation': s, 'seed': c['seed'], 'P0_exact': P0}
    # noise floor: exact samples of the same size
    rng = np.random.default_rng(np.random.SeedSequence([c['seed'], 55, int(r * 1000), int(s * 10)]))
    null = []
    for _ in range(N_NULL):
        comp = rng.choice(3, size=M, p=weights)
        null.append(distances(means[comp] + rng.normal(0, np.sqrt(b), (M, 2)), ref_self))
    null = np.array(null)
    floor = {'null_energy_mean': float(null[:, 0].mean()), 'null_energy_q95': float(np.quantile(null[:, 0], .95)),
             'null_mmd_mean': float(null[:, 1].mean()), 'null_mmd_q95': float(np.quantile(null[:, 1], .95))}
    rows = []
    xa = rk4_sample(T0, V * np.linspace(1, 0, 513) ** 2, means, weights, b)          # E4 anchor
    e, k = distances(xa, ref_self)
    rows.append({**meta, 'sampler': 'rk4_anchor', 'schedule': 'quadratic', 'steps': 512, 'nfe': 2048,
                 'energy': e, 'mmd': k, 'abs_Delta0': abs(rare_region(xa, means).mean() - P0), **floor})
    for N in STEPS:
        for sc in SCHEDS:
            g = grid_for(sc, N, r, s, b, V)
            for name, fn in SAMPLERS.items():
                x = fn(T0, g, means, weights, b)
                if not np.all(np.isfinite(x)):
                    rows.append({**meta, 'sampler': name, 'schedule': sc, 'steps': N, 'nfe': N, 'finite': False, **floor})
                    continue
                e, k = distances(x, ref_self)
                ph = float(rare_region(x, means).mean())
                rows.append({**meta, 'sampler': name, 'schedule': sc, 'steps': N, 'nfe': N, 'finite': True,
                             'energy': e, 'mmd': k, 'P_hat0': ph, 'abs_Delta0': abs(ph - P0),
                             'Delta0_se': float(np.sqrt(ph * (1 - ph) / M)), **floor})
    print(f"{c['name']}: {time.time() - t0:.0f}s", flush=True)
    return rows


# ---------------------------------------------------------------- analysis
def case_boot(df, a, base, key, rng, n_boot=4000):
    """Mean over decision cells of key(a) - key(base); 95% CI resampling the 12 cases."""
    sub = df[df.steps.isin(DEC_STEPS) & df.sampler.isin(list(SAMPLERS))]
    piv = sub.pivot_table(index=['case', 'sampler', 'steps'], columns='schedule', values=key)
    diff = (piv[a] - piv[base]).groupby(level='case').mean()
    cases = diff.index.values
    boots = [diff.loc[rng.choice(cases, len(cases))].mean() for _ in range(n_boot)]
    # relative change of the mean EXCESS over the exact-sampling floor (ratio of means, not mean of ratios:
    # unbiased distances can be ~0 or negative, which makes per-cell ratios meaningless)
    fl = sub.drop_duplicates('case').set_index('case')[f'null_{key}_mean']
    ex = lambda col: (piv[col] - fl.reindex(piv.index.get_level_values('case')).values).mean()
    rel = float(ex(a) / ex(base) - 1)
    return float(diff.mean()), *np.percentile(boots, [2.5, 97.5]), rel


def analyse(df):
    fr = json.loads((OUT / 'frozen_settings.json').read_text())['schedule_name']
    an = df[df.sampler == 'rk4_anchor']
    print('\n(1) Noise floor (exact samples, n=5,000) and RK4 anchor, per case')
    print(f"{'case':34s}{'energy floor mean/q95':>26s}{'anchor':>10s}{'mmd floor mean/q95':>28s}{'anchor':>11s}")
    for _, x in an.iterrows():
        print(f"{x.case:34s}{x.null_energy_mean:12.5f}/{x.null_energy_q95:.5f}{x.energy:10.5f}"
              f"{x.null_mmd_mean:+14.6f}/{x.null_mmd_q95:+.6f}{x.mmd:+11.6f}")
    print(f"  anchor above floor q95: energy {int((an.energy > an.null_energy_q95).sum())}/12, "
          f"mmd {int((an.mmd > an.null_mmd_q95).sum())}/12")

    g = df[df.sampler.isin(list(SAMPLERS)) & df.steps.isin(DEC_STEPS)].copy()
    g['e_ex'] = g.energy - g.null_energy_mean
    g['m_ex'] = g.mmd - g.null_mmd_mean
    g['e_above'] = g.energy > g.null_energy_q95
    g['m_above'] = g.mmd > g.null_mmd_q95
    print('\n(2) N in 4..32: mean excess over floor mean (energy, mmd x1e3); share of runs above floor q95')
    t = g.groupby(['sampler', 'schedule']).agg(energy_excess=('e_ex', 'mean'), mmd_excess_e3=('m_ex', lambda v: 1e3 * v.mean()),
                                              energy_above=('e_above', 'mean'), mmd_above=('m_above', 'mean'))
    print(t.round(4).to_string())
    print('\n    share above floor q95 by N (energy / mmd), all samplers, schedules uniform/quadratic/logvar/frozen')
    for N in STEPS:
        h = df[(df.steps == N) & df.sampler.isin(list(SAMPLERS)) & df.schedule.isin(['uniform', 'quadratic', 'logvar', fr])]
        print(f'    N={N:4d}: ' + '  '.join(
            f"{sc}: {np.mean(h[h.schedule == sc].energy > h[h.schedule == sc].null_energy_q95):.2f}/"
            f"{np.mean(h[h.schedule == sc].mmd > h[h.schedule == sc].null_mmd_q95):.2f}"
            for sc in ['uniform', 'quadratic', 'logvar', fr]))

    print(f'\n(3) Frozen {fr} minus baseline over 144 decision cells (negative = closer to reference); '
          f'95% CI bootstrap over 12 cases; relative change in mean excess over the floor')
    rng = np.random.default_rng(5)
    for base in ['logvar', 'quadratic']:
        for key in ['energy', 'mmd']:
            m, lo, hi, rel = case_boot(df, fr, base, key, rng)
            print(f'    vs {base:9s} {key:6s}: {m:+.6f}  [{lo:+.6f}, {hi:+.6f}]   relative {rel:+.1%}')
        for samp in SAMPLERS:
            m, lo, hi, rel = case_boot(df[df.sampler == samp], fr, base, 'energy', rng)
            print(f'        {samp:6s} energy {m:+.6f}  [{lo:+.6f}, {hi:+.6f}]   relative {rel:+.1%}')

    print('\n(4) Trade-off: rare frequency within 2 SE of exact P(0) but distance above floor q95 (N in 4..32)')
    ok_rare = g.abs_Delta0 <= 2 * g.Delta0_se
    for samp in SAMPLERS:
        s = g.sampler == samp
        print(f'    {samp:6s} rare-accurate runs {int((ok_rare & s).sum()):4d}/{int(s.sum())}; of those, above floor: '
              f'energy {int((ok_rare & s & g.e_above).sum())}, mmd {int((ok_rare & s & g.m_above).sum())}')
    rho = g[['abs_Delta0', 'energy', 'mmd']].corr(method='spearman')
    print(f"    Spearman |Delta0| vs energy {rho.loc['abs_Delta0', 'energy']:.2f}, vs mmd {rho.loc['abs_Delta0', 'mmd']:.2f}")


# ---------------------------------------------------------------- figures
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SAMP_TITLE = {'euler': 'Euler', 'ddim': 'DDIM', 'dpm': 'DPM-Solver++(2M)'}


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)


def plots(df):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.report_figures import schedules
    cells = sorted(set(zip(df.rare_weight, df.separation)), key=lambda c: (c[1], c[0]))
    samps = list(SAMPLERS)
    fig, axes = plt.subplots(len(samps), len(cells), figsize=(13, 8.2), sharex=True, squeeze=False)
    for i, samp in enumerate(samps):
        for j, (r, s) in enumerate(cells):
            ax = axes[i, j]; _style(ax)
            cd = df[(df.rare_weight == r) & (df.separation == s)]
            fl = cd[cd.sampler == 'rk4_anchor']
            ax.axhspan(0, fl.null_energy_q95.mean(), color='#ededed', lw=0, zorder=0, label='exact-sampling floor (95%)')
            for sc, lab, col, ls, mk in schedules():
                d = cd[(cd.sampler == samp) & (cd.schedule == sc)].groupby('nfe').energy
                m, sd = d.mean(), d.std(ddof=1)
                ax.errorbar(m.index, m, yerr=1.96 * sd / np.sqrt(d.size()), color=col, ls=ls, marker=mk, ms=4,
                            lw=1.6, elinewidth=1, capsize=0, label=lab, zorder=3)
            ax.set_xscale('log', base=2)
            # unbiased estimates can dip below 0 near the floor: symlog keeps them on the axis
            ax.set_yscale('symlog', linthresh=1e-4, linscale=.5)
            ax.set_ylim(-2e-4, None)
            ax.set_title(f'{SAMP_TITLE[samp]}  ·  r = {r:g}, s = {s:g}', fontsize=9, color=INK, loc='left')
            if j == 0:
                ax.set_ylabel('energy distance to reference', fontsize=8, color=INK2)
            if i == len(samps) - 1:
                ax.set_xlabel('score evaluations', fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(OUT / 'quality_vs_steps.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'quality_vs_steps.png'}")

    # trade-off scatter: rare error (in SE units) vs distance excess (in floor units)
    g = df[df.sampler.isin(samps) & df.steps.isin(DEC_STEPS)].copy()
    g['z_rare'] = g.abs_Delta0 / g.Delta0_se
    g['e_rel'] = g.energy / g.null_energy_q95
    g['m_rel'] = (g.mmd - g.null_mmd_mean) / (g.null_mmd_q95 - g.null_mmd_mean)
    cols = ['#257de0', '#f47230', '#00b894']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, xl in [(axes[0], 'e_rel', 'energy distance ÷ exact-sampling 95% floor'),
                        (axes[1], 'm_rel', 'MMD (h = 0.35) excess, in units of the floor spread')]:
        _style(ax)
        for samp, col in zip(samps, cols):
            d = g[g.sampler == samp]
            ax.scatter(d[key], d.z_rare, s=12, color=col, alpha=.75, edgecolor='white', lw=.3,
                       label=SAMP_TITLE[samp], zorder=3)
        ax.axhline(2, color=INK2, lw=1, ls='--'); ax.axvline(1, color=INK2, lw=1, ls='--')
        ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=1); ax.set_ylim(0, None)
        ax.set_xlabel(xl, fontsize=8, color=INK2)
        ax.set_ylabel('|rare-frequency error| ÷ its SE', fontsize=8, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout()
    fig.savefig(OUT / 'quality_tradeoff.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'quality_tradeoff.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--plots-only', action='store_true')
    a = ap.parse_args()
    path = OUT / 'quality_runs.csv'
    if not a.plots_only:
        with Pool(a.workers) as pool:
            rows = [x for rs in pool.imap_unordered(run_case, dev_cases()) for x in rs]
        keys = list(dict.fromkeys(k for x in rows for k in x))
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)
        print(f'wrote {path}')
    df = pd.read_csv(path)
    analyse(df)
    plots(df)


if __name__ == '__main__':
    main()

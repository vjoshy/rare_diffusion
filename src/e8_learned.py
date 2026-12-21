"""E8 -- Repeat the decisive comparison with the LEARNED score (E7 checkpoints). Development cases only.

Same terminal points, grids, samplers, budgets and statistics as the frozen E4 comparison; the only change
is the score function: each case uses its own fixed E7 checkpoint (src/score_net.learned_score) for every
sampler and schedule. src/samplers.py is not modified: inside each worker process the module-level `score`
that the samplers call is swapped for the learned one.

Runs   12 development cases x samplers {euler, ddim, dpm} x schedules {uniform, quadratic, logvar,
       prob_a0.75 (frozen)} x N in {4, 8, 16, 32}; plus two RK4 anchors (quadratic grid, 512 steps) from the
       same terminal points: one with the exact score (= E4 anchor) and one with the learned score.
       The probability grid is built from the case's (r, s) exactly as frozen; it does not use the network.
Questions
  Q1  Allocation: frozen alpha vs logvar (and vs quadratic) with the learned score -- primary statistic of
      the freeze, |P_hat(0) - P(0)| difference, exact P(0), terminal-index bootstrap shared within a case
      (2,000 reps) -- next to the same statistic with the exact score (E4 hits).
  Q2  Mechanism: does the E3 account still explain the discretization error when the score is learned?
      Discretization error here = learned-score run minus learned-score RK4 anchor (same points);
      compared with the width prediction (Euler) and the last-jump prediction (DDIM / DPM).
  Q3  Overall quality: energy distance and MMD (h = 0.35) to the reference, excess over the E5 floor.
  Q4  Model error at this budget: learned-score run minus exact-score run, same grid and points.

Outputs  results/e8_runs.csv, results/e8_hits.npz, results/e8_allocation.png, results/e8_errors.png
Usage    python -m src.e8_learned [--workers 6] [--analysis-only]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import argparse, csv, json, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
SAMPS = ['euler', 'ddim', 'dpm']
NS = [4, 8, 16, 32]
N_BOOT = 2000


def frozen():
    f = json.loads((OUT / 'frozen_settings.json').read_text())
    return f['schedule_name'], f['final_protocol']['schedules']


def run_case(c):
    import src.samplers as S
    from src.samplers import SAMPLERS, rk4_sample
    from src.starter import rare_region, score as exact_score
    from src.sweep import load_case
    from src.prob_alloc import P
    from src.prob_alloc_experiment import grid_for
    from src.score_net import learned_score
    from src.mechanism import predict, predict_last
    import src.quality as Q
    t0 = time.time()
    _, scheds = frozen()
    d = load_case(c)
    means, weights, b, V = d['means'], d['weights'], float(d['base_variance']), float(d['terminal_variance'])
    r, s = c['rare_weight'], c['separation']
    T0 = d['terminal'].astype(float)
    M = len(T0)
    P0 = float(P(0., r, s, b))
    Q.REF = d['reference'][:Q.N_REF].astype(float)
    ref_self = Q.self_terms(Q.REF)
    fl = pd.read_csv(OUT / 'quality_runs.csv')
    fl = fl[(fl.case == c['name']) & (fl.sampler == 'rk4_anchor')].iloc[0]
    fn = learned_score(c['name'])
    ag = V * np.linspace(1, 0, 513) ** 2
    hits = {}
    S.score = exact_score
    # E3 predictions describe the EXACT model: compute them before the learned score is swapped in
    preds = {}
    for samp in SAMPS:
        for sc in scheds:
            for N in NS:
                g = grid_for(sc, N, r, s, b, V)
                preds[(samp, sc, N)] = (predict(samp, g, r, s)[2], predict_last(samp, g, r, s))
    hits['anchor_exact'] = rare_region(rk4_sample(T0, ag, means, weights, b), means)
    S.score = lambda x, v, *a: fn(x, v)
    try:
        xa = rk4_sample(T0, ag, means, weights, b)
        hits['anchor_learned'] = rare_region(xa, means)
        rows = []
        meta = {'case': c['name'], 'rare_weight': r, 'separation': s, 'seed': c['seed'], 'P0_exact': P0}
        e, k = Q.distances(xa, ref_self)
        rows.append({**meta, 'sampler': 'rk4_anchor_learned', 'schedule': 'quadratic', 'steps': 512,
                     'P_hat0': float(hits['anchor_learned'].mean()), 'energy': e, 'mmd': k})
        for samp in SAMPS:
            for sc in scheds:
                for N in NS:
                    g = grid_for(sc, N, r, s, b, V)
                    x = SAMPLERS[samp](T0, g, means, weights, b)
                    h = rare_region(x, means)
                    hits[f'{samp}|{sc}|{N}'] = h
                    e, k = Q.distances(x, ref_self) if np.all(np.isfinite(x)) else (np.nan, np.nan)
                    pd_l = h.astype(float) - hits['anchor_learned']
                    pd_e = h.astype(float) - hits['anchor_exact']
                    pw, pl = preds[(samp, sc, N)]
                    rows.append({**meta, 'sampler': samp, 'schedule': sc, 'steps': N, 'nfe': N,
                                 'finite': bool(np.all(np.isfinite(x))), 'P_hat0': float(h.mean()),
                                 'abs_Delta0': abs(float(h.mean()) - P0),
                                 'Delta0_se': float(np.sqrt(h.mean() * (1 - h.mean()) / M)),
                                 'disc_err': float(pd_l.mean()), 'disc_se': float(pd_l.std(ddof=1) / np.sqrt(M)),
                                 'total_err_vs_exact_anchor': float(pd_e.mean()),
                                 'pred_width': pw, 'pred_last': pl,
                                 'energy': e, 'mmd': k,
                                 'energy_excess': e - fl.null_energy_mean, 'mmd_excess': k - fl.null_mmd_mean})
    finally:
        S.score = exact_score
    print(f"{c['name']}: {time.time() - t0:.0f}s", flush=True)
    return c['name'], rows, hits


# ---------------------------------------------------------------- analysis
def boot_compare(hits_by_case, P0s, a, base, rng):
    """Mean over (case, sampler, N) of |P_a - P0| - |P_base - P0| per sampler and pooled, with a bootstrap of
    terminal indices shared within each case."""
    est, reps = {}, {}
    for case, H in hits_by_case.items():
        P0 = P0s[case]
        M = len(next(iter(H.values())))
        W = rng.multinomial(M, np.full(M, 1 / M), size=N_BOOT).astype(float) / M
        for samp in SAMPS:
            for N in NS:
                ha, hb = H[f'{samp}|{a}|{N}'].astype(float), H[f'{samp}|{base}|{N}'].astype(float)
                est.setdefault(samp, []).append(abs(ha.mean() - P0) - abs(hb.mean() - P0))
                reps.setdefault(samp, []).append(np.abs(W @ ha - P0) - np.abs(W @ hb - P0))
    out = {}
    for samp in SAMPS + ['all']:
        ss = SAMPS if samp == 'all' else [samp]
        e = np.mean(sum((est[x] for x in ss), []))
        rr = np.mean(np.stack(sum((reps[x] for x in ss), [])), 0)
        out[samp] = (float(e), *map(float, np.percentile(rr, [2.5, 97.5])))
    return out


def load_exact_hits(cases, scheds):
    z = np.load(OUT / 'prob_alloc_hits.npz')
    H = {}
    for c in cases:
        H[c] = {f'{s}|{sc}|{N}': z[f'{c}|{s}|{sc}|{N}'] for s in SAMPS for sc in scheds for N in NS}
        H[c]['anchor'] = z[f'{c}|anchor']
    return H


def analyse(df, hits_l):
    fr, scheds = frozen()
    cases = sorted(hits_l)
    hits_e = load_exact_hits(cases, scheds)
    P0s = df.groupby('case').P0_exact.first().to_dict()
    rng = np.random.default_rng(20261218)
    res = {}
    print('Q1  Allocation, primary statistic (negative = frozen schedule closer to exact P(0)); 95% bootstrap CI')
    for base in ['logvar', 'quadratic']:
        for lab, H in [('exact score  ', hits_e), ('learned score', hits_l)]:
            r = boot_compare(H, P0s, fr, base, rng)
            res[(base, lab.strip())] = r
            print(f'  {fr} vs {base:9s} {lab}: ' + '  '.join(
                f'{s} {m:+.5f} [{lo:+.5f},{hi:+.5f}]' for s, (m, lo, hi) in r.items()))

    g = df[df.sampler.isin(SAMPS)].copy()
    print('\nQ2  Mechanism with the learned score: discretization error (vs learned-score anchor) vs E3 predictions')
    for samp, pk in [('euler', 'pred_width'), ('ddim', 'pred_last'), ('dpm', 'pred_last')]:
        for lab, sel in [('s=0.8', g.separation == .8), ('s=2.0', g.separation == 2.)]:
            x = g[(g.sampler == samp) & sel]
            print(f'  {samp:5s} {lab}: corr({pk}, disc_err) = {np.corrcoef(x[pk], x.disc_err)[0, 1]:.3f}   '
                  f'mean|resid| = {np.mean(np.abs(x.disc_err - x[pk])):.4f}   mean|disc_err| = {np.mean(np.abs(x.disc_err)):.4f}')

    print('\nQ3  Overall quality with the learned score: mean excess over the exact-sampling floor (N 4..32)')
    t = g.groupby(['sampler', 'schedule'])[['energy_excess', 'mmd_excess']].mean()
    print(t.round(5).to_string())
    for samp in SAMPS + ['all']:
        x = g if samp == 'all' else g[g.sampler == samp]
        ef, el = x[x.schedule == fr].energy_excess.mean(), x[x.schedule == 'logvar'].energy_excess.mean()
        mf, ml = x[x.schedule == fr].mmd_excess.mean(), x[x.schedule == 'logvar'].mmd_excess.mean()
        print(f'  {samp:5s} {fr} vs logvar: energy {ef / el - 1:+.1%}, mmd {mf / ml - 1:+.1%}')
    an = df[df.sampler == 'rk4_anchor_learned']
    print(f"  learned-score RK4 anchor: mean energy {an.energy.mean():.5f}, mmd {an.mmd.mean():.6f}")

    print('\nQ4  Model error at this budget: learned-score run minus exact-score run, same grid and points')
    rows = []
    for c in cases:
        for samp in SAMPS:
            for sc in scheds:
                for N in NS:
                    k = f'{samp}|{sc}|{N}'
                    dd = hits_l[c][k].astype(float) - hits_e[c][k]
                    rows.append({'case': c, 'sampler': samp, 'schedule': sc, 'steps': N, 'model_err': dd.mean(),
                                 'model_se': dd.std(ddof=1) / np.sqrt(len(dd))})
    me = pd.DataFrame(rows)
    me['sig'] = np.abs(me.model_err) > 3 * me.model_se
    print(me.groupby('sampler').agg(mean_model_err=('model_err', 'mean'), mean_abs=('model_err', lambda v: np.abs(v).mean()),
                                    share_sig=('sig', 'mean')).round(4).to_string())
    anc = np.array([(hits_l[c]['anchor_learned'].astype(float) - hits_l[c]['anchor_exact']).mean() for c in cases])
    print(f'  at convergence (RK4 512): mean {anc.mean():+.4f}, range [{anc.min():+.4f}, {anc.max():+.4f}]')
    # schedule ranking preserved?
    agree, tot = 0, 0
    le = df[df.sampler.isin(SAMPS)].set_index(['case', 'sampler', 'steps', 'schedule']).abs_Delta0
    ex = pd.read_csv(OUT / 'prob_alloc_runs.csv').set_index(['case', 'sampler', 'steps', 'schedule']).abs_Delta0
    for (c, samp, N), x in le.groupby(level=[0, 1, 2]):
        if (x.droplevel([0, 1, 2]).idxmin() == ex.loc[(c, samp, N)].loc[scheds].idxmin()):
            agree += 1
        tot += 1
    print(f'  best schedule (lowest |Delta0|) same as with exact score in {agree}/{tot} (case, sampler, N) cells')
    return res, me


# ---------------------------------------------------------------- figures
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SAMP_TITLE = {'euler': 'Euler', 'ddim': 'DDIM', 'dpm': 'DPM-Solver++(2M)', 'all': 'all samplers'}


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)


def fig_allocation(res):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fr, _ = frozen()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    ys = np.arange(4)[::-1]
    for ax, base in zip(axes, ['logvar', 'quadratic']):
        _style(ax); ax.grid(axis='y', visible=False)
        ax.axvline(0, color=INK2, lw=1)
        for k, (lab, col, off) in enumerate([('exact score', '#257de0', .13), ('learned score', '#f47230', -.13)]):
            r = res[(base, lab)]
            for y, samp in zip(ys, SAMPS + ['all']):
                m, lo, hi = r[samp]
                ax.errorbar(m, y + off, xerr=[[m - lo], [hi - m]], fmt='o', color=col, ms=6, elinewidth=1.6,
                            capsize=0, label=lab if y == ys[0] else None, zorder=3)
        ax.set_yticks(ys, [SAMP_TITLE[s] for s in SAMPS + ['all']], fontsize=8.5)
        ax.set_xlabel(f'|error| with α = 0.75 minus |error| with {base}', fontsize=8, color=INK2)
        ax.set_title(f'vs {"log-variance" if base == "logvar" else base}', fontsize=9, loc='left')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.08))
    fig.tight_layout()
    fig.savefig(OUT / 'e8_allocation.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'e8_allocation.png'}")


def fig_errors(df):
    """Total error vs the exact-score anchor: learned score (solid) and exact score (faded), 4 schedules."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from src.report_figures import schedules
    ex = pd.read_csv(OUT / 'prob_alloc_runs.csv')
    cells = sorted(set(zip(df.rare_weight, df.separation)), key=lambda c: (c[1], c[0]))
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.2), sharex=True, squeeze=False)
    for i, samp in enumerate(SAMPS):
        for j, (r, s) in enumerate(cells):
            ax = axes[i, j]; _style(ax); ax.axhline(0, color=INK2, lw=.8)
            for sc, lab, col, ls, mk in schedules():
                L = df[(df.sampler == samp) & (df.schedule == sc) & (df.rare_weight == r) & (df.separation == s)]
                E = ex[(ex.sampler == samp) & (ex.schedule == sc) & (ex.rare_weight == r) & (ex.separation == s)
                       & ex.steps.isin(NS)]
                le, ee = L.groupby('steps').total_err_vs_exact_anchor.mean(), E.groupby('steps').paired_err.mean()
                ax.plot(ee.index, ee, color=col, ls=ls, lw=1.2, alpha=.35)
                ax.plot(le.index, le, color=col, ls=ls, marker=mk, ms=4, lw=1.8, label=lab)
            ax.set_xscale('log', base=2); ax.set_xticks(NS, [str(n) for n in NS])
            ax.set_title(f'{SAMP_TITLE[samp]}  ·  r = {r:g}, s = {s:g}', fontsize=9, loc='left')
            if j == 0:
                ax.set_ylabel('generated − exact-score RK4 anchor', fontsize=8, color=INK2)
            if i == 2:
                ax.set_xlabel('score evaluations', fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, lw=1.8), Line2D([], [], color=INK2, lw=1.2, alpha=.35)]
    l += ['learned score', 'exact score']
    fig.legend(h, l, loc='upper center', ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(OUT / 'e8_errors.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'e8_errors.png'}")


def main():
    from src.prob_alloc_experiment import dev_cases
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--analysis-only', action='store_true')
    a = ap.parse_args()
    if not a.analysis_only:
        with Pool(a.workers) as pool:
            out = list(pool.imap_unordered(run_case, dev_cases()))
        rows = [r for _, rs, _ in out for r in rs]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / 'e8_runs.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)
        np.savez_compressed(OUT / 'e8_hits.npz', **{f'{c}|{k}': v for c, _, h in out for k, v in h.items()})
        print(f"wrote {OUT / 'e8_runs.csv'}, {OUT / 'e8_hits.npz'}")
    df = pd.read_csv(OUT / 'e8_runs.csv')
    z = np.load(OUT / 'e8_hits.npz')
    hits_l = {}
    for k in z.files:
        c, rest = k.split('|', 1)
        hits_l.setdefault(c, {})[rest] = z[k]
    res, _ = analyse(df, hits_l)
    fig_allocation(res)
    fig_errors(df)


if __name__ == '__main__':
    main()

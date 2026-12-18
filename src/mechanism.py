"""E3 -- Mechanism: what makes the rare-region error large? Development only; never reads data/final.

Claim under test (variance-inflation / boundary-spill):
  For one Gaussian component N(m, bI) the PF-ODE is linear, so any of our solvers maps
  x_T - m to c_N (x_T - m) with a scalar c_N that depends only on the solver and the grid.
  The exact flow has c = sqrt(b / (b + V)). A coarse solver therefore leaves an *effective*
  residual variance
        v_eff = c_N^2 (b + V) - b            (> 0: under-contraction, e.g. Euler;
                                               < 0: over-contraction, possible for DDIM)
  If the rare-region error is caused by components that come out too wide (or too narrow),
  mass of the two COMMON components spills across the Voronoi boundary and
        predicted error = P(v_eff) - P(0),     P from prob_alloc (exact closed form).
  This is a zero-parameter prediction: nothing is fitted to the sampled data.

Competing explanations and what each predicts:
  rarity      -> the rare mode is under-resolved, so the rare region is UNDER-represented and
                 more so as r shrinks. Spill predicts the opposite sign (over-representation)
                 with a dependence on r that is fully given by P: net error = inflow from the
                 commons (weight 1-r) minus outflow of the rare component (weight r), so the
                 absolute error grows as r shrinks, at the rate the closed form gives.
  separation  -> spill predicts a NON-MONOTONE curve in s: no boundary mass to move when the
                 components overlap completely (tiny s) or are far apart (large s).
  placement   -> spill predicts that schedules / band ablations matter only through v_eff:
                 runs with different grids but the same v_eff give the same error.
  Second zero-parameter prediction (last jump): draw exact samples from p_{v_{N-1}} and apply
  only the solver's final step to 0, pred_last = Pr(final point in R) - P(0) (MC, 200k draws,
  common random numbers). It keeps the full mixture posterior but ignores all earlier steps.
  DDIM / DPM-Solver++ end with the denoiser D(x, v_{N-1}); for a point between two components D is
  a posterior-weighted average of means, which sends boundary points onto the boundary, so the
  single-component linearization (v_eff) is not expected to hold for them.
  Where spill is expected to fail: well-separated components, where the boundary sits in the
  far tail of every component and errors from steering a point to the wrong component at
  intermediate noise can dominate. The residual (measured - predicted) measures that.

Design (exact score, fixed RNG streams, M terminal draws per case, 3 seeds):
  A  rarity sweep      r in R_GRID at s in {0.8, 1.2, 2.0}
  B  separation sweep  s in S_GRID at r in {0.02, 0.08}
  C  band ablation     total N = 24 steps; the log(b+v) range is split in 3 equal bands and one
                       band gets 2 steps (others 11); 'balanced' = 8/8/8 = logvar(24)
  D  replication       the 12 supplied development files (M = 5,000)
  No (r, s) equals a final pair ((0.04, 1.4), (0.01, 2.8)).
  Samplers euler, ddim, dpm (1 score eval / step); schedules uniform, quadratic, logvar;
  N in {4, 8, 16, 32}. Outcome: paired error vs an RK4 anchor (log grid, 256 steps = 1,024
  evals) from the SAME terminal points, SE = sd(d_i)/sqrt(M). The anchor is checked against
  RK4 with 512 steps on every case.

Outputs  results/mechanism_runs.csv, results/mechanism_slopes.csv,
         results/mech_{rarity,separation,collapse,bands}.png
Usage    python -m src.mechanism [--quick] [--workers 8]
"""
from pathlib import Path
import argparse, csv, json, time
from multiprocessing import Pool
import numpy as np
from src.starter import rare_region
from src.sweep import SCHEDULES
from src.samplers import SAMPLERS, rk4_sample
from src.prob_alloc import P, log_grid

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
B, V = .35 ** 2, 16.
SEEDS = [940, 941, 942]
M_SIM = 10_000
R_GRID = [.005, .01, .02, .05, .1, .2, .3]
S_RARITY = [.8, 1.2, 2.]
S_GRID = [.4, .6, .8, 1., 1.2, 1.6, 2., 2.4, 3., 3.6]
R_SEP = [.02, .08]
STEPS = [4, 8, 16, 32]
SCHEDS = ['uniform', 'quadratic', 'logvar']
SAMPS = ['euler', 'ddim', 'dpm']
BANDS = ['balanced', 'coarse_high', 'coarse_mid', 'coarse_low']
BAND_S = [.8, 1.2, 2.]
FINAL_PAIRS = {(.04, 1.4), (.01, 2.8)}


# ---------------------------------------------------------------- grids and prediction
def grid_for(sched, N):
    if sched == 'logvar':
        return log_grid(N, V, B)
    return V * SCHEDULES[sched](np.linspace(1, 0, N + 1))


def band_grid(kind, N=24, coarse=2):
    """Descending grid; 3 equal bands in log(b+v), one band gets `coarse` steps."""
    lo, hi = np.log(B), np.log(B + V)
    edges = np.linspace(hi, lo, 4)                                # high, mid, low bands (descending)
    fine = (N - coarse) // 2
    counts = {'balanced': [8, 8, 8], 'coarse_high': [coarse, fine, fine],
              'coarse_mid': [fine, coarse, fine], 'coarse_low': [fine, fine, coarse]}[kind]
    assert sum(counts) == N
    pts = [np.linspace(edges[k], edges[k + 1], c + 1)[:-1] for k, c in enumerate(counts)] + [[lo]]
    g = np.exp(np.concatenate(pts)) - B
    g[0], g[-1] = V, 0.
    return g


def v_eff(sampler, grid):
    """Residual variance left by the solver on a single N(0, bI) component (zero-cost, 1 trajectory)."""
    x = SAMPLERS[sampler](np.array([[1., 0.]]), grid, np.zeros((1, 2)), np.ones(1), B)
    c = x[0, 0]
    return c * c * (B + V) - B, c


N_LAST = 200_000


def predict_last(sampler, grid, r, s):
    """Exact draws at the penultimate variance, then only the solver's last step."""
    v1 = float(grid[-2])
    rng = np.random.default_rng(np.random.SeedSequence([12345, int(round(r * 1e4)), int(round(s * 100))]))
    means = np.array([[-s, 0.], [s, 0.], [0., s]])
    weights = np.array([(1 - r) / 2, (1 - r) / 2, r])
    comp = rng.choice(3, size=N_LAST, p=weights)
    x = means[comp] + rng.normal(0, np.sqrt(B + v1), (N_LAST, 2))
    y = SAMPLERS[sampler](x, np.array([v1, 0.]), means, weights, B)
    return float(rare_region(y, means).mean() - P(0., r, s, B))


def predict(sampler, grid, r, s):
    ve, c = v_eff(sampler, grid)
    return ve, c, float(P(ve, r, s, B) - P(0., r, s, B))


# ---------------------------------------------------------------- one case
def simulate_case(r, s, seed, M):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3, int(round(r * 1e4)), int(round(s * 100))]))
    means = np.array([[-s, 0.], [s, 0.], [0., s]])
    weights = np.array([(1 - r) / 2, (1 - r) / 2, r])
    comp = rng.choice(3, size=M, p=weights)
    terminal = means[comp] + rng.normal(0, np.sqrt(B + V), (M, 2))
    return means, weights, terminal


def run_case(job):
    src, r, s, seed, parts, M, file = job
    if file is None:
        means, weights, terminal = simulate_case(r, s, seed, M)
    else:
        d = np.load(file)
        means, weights, terminal = d['means'], d['weights'], d['terminal'].astype(float)
        assert abs(float(d['base_variance']) - B) < 1e-12 and abs(float(d['terminal_variance']) - V) < 1e-12
    t0 = time.time()
    anchor = rare_region(rk4_sample(terminal, log_grid(256, V, B), means, weights, B), means)
    check = rare_region(rk4_sample(terminal, log_grid(512, V, B), means, weights, B), means)
    anchor_flips = int(np.sum(anchor != check))
    base = {'source': src, 'rare_weight': r, 'separation': s, 'seed': seed, 'M': len(terminal),
            'P0_exact': float(P(0., r, s, B)), 'anchor_prob': float(anchor.mean()),
            'anchor_flips_vs_rk4_512': anchor_flips}
    jobs = []
    if 'main' in parts:
        jobs += [(samp, sch, N, grid_for(sch, N)) for samp in SAMPS for sch in SCHEDS for N in STEPS]
    if 'bands' in parts:
        jobs += [(samp, b, 24, band_grid(b)) for samp in SAMPS for b in BANDS]
    rows = []
    for samp, sch, N, grid in jobs:
        hit = rare_region(SAMPLERS[samp](terminal, grid, means, weights, B), means)
        dif = hit.astype(float) - anchor.astype(float)
        ve, c, pred = predict(samp, grid, r, s)
        rows.append({**base, 'sampler': samp, 'schedule': sch, 'steps': N, 'nfe': N,
                     'c_N': c, 'c_exact': np.sqrt(B / (B + V)), 'v_eff': ve,
                     'pred_error': pred, 'paired_error': float(dif.mean()),
                     'paired_se': float(dif.std(ddof=1) / np.sqrt(len(dif))),
                     'flips_in': int(np.sum(hit & ~anchor)), 'flips_out': int(np.sum(~hit & anchor)),
                     'residual': float(dif.mean()) - pred,
                     'v_penultimate': float(grid[-2]), 'pred_last': predict_last(samp, grid, r, s)})
    print(f'{src:>9} r={r:<6g} s={s:<4g} seed={seed}  anchor flips vs rk4-512: {anchor_flips}  '
          f'({time.time() - t0:.1f}s)', flush=True)
    return rows


def build_jobs(quick):
    seeds = SEEDS[:1] if quick else SEEDS
    M = 2000 if quick else M_SIM
    parts = {}
    for s in S_RARITY:
        for r in R_GRID:
            parts.setdefault((r, s), set()).add('main')
    for r in R_SEP:
        for s in S_GRID:
            parts.setdefault((r, s), set()).add('main')
    for s in BAND_S:
        parts.setdefault((.02, s), set()).add('bands')
    assert not FINAL_PAIRS & set(parts), 'a reserved final (r, s) pair is in the design'
    jobs = [('sim', r, s, seed, tuple(sorted(p)), M, None) for (r, s), p in parts.items() for seed in seeds]
    man = json.loads((ROOT / 'data/manifest.json').read_text())['cases']
    for c in man:
        if c['split'] != 'development':
            continue
        if quick and c['seed'] != 940:
            continue
        jobs.append(('dev_file', c['rare_weight'], c['separation'], c['seed'], ('main',), None,
                     str(ROOT / 'data/development' / f"{c['name']}.npz")))
    return jobs


# ---------------------------------------------------------------- analysis
def agg(rows, keys):
    """Mean over seeds of paired error; SE combines between-seed spread and within-seed MC SE."""
    groups = {}
    for x in rows:
        groups.setdefault(tuple(x[k] for k in keys), []).append(x)
    out = {}
    for k, g in groups.items():
        e = np.array([x['paired_error'] for x in g])
        mc = np.sqrt(np.mean([x['paired_se'] ** 2 for x in g]) / len(g))
        between = e.std(ddof=1) / np.sqrt(len(e)) if len(e) > 1 else 0.
        out[k] = {'mean': float(e.mean()), 'se': float(max(mc, between)), 'n': len(g),
                  'pred': float(np.mean([x['pred_error'] for x in g]))}
    return out


def rarity_slopes(rows):
    """OLS of paired error on log10(r) at each (sampler, schedule, N, s), seeds pooled."""
    out = []
    sub = [x for x in rows if x['source'] == 'sim' and x['separation'] in S_RARITY and x['schedule'] in SCHEDS
           and x['rare_weight'] in R_GRID]
    keys = sorted({(x['sampler'], x['schedule'], x['steps'], x['separation']) for x in sub})
    for k in keys:
        g = [x for x in sub if (x['sampler'], x['schedule'], x['steps'], x['separation']) == k]
        lr = np.log10([x['rare_weight'] for x in g])
        y = np.array([x['paired_error'] for x in g])
        pr = np.array([x['pred_error'] for x in g])
        X = np.c_[np.ones_like(lr), lr]
        beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        sig2 = np.sum((y - X @ beta) ** 2) / (len(y) - 2)
        se = np.sqrt(sig2 * np.linalg.inv(X.T @ X)[1, 1])
        pb = np.linalg.lstsq(X, pr, rcond=None)[0][1]
        rng_e = [np.mean([x['paired_error'] for x in g if x['rare_weight'] == rr]) for rr in (min(R_GRID), max(R_GRID))]
        out.append({'sampler': k[0], 'schedule': k[1], 'steps': k[2], 'separation': k[3],
                    'slope_per_decade_r': float(beta[1]), 'slope_se': float(se),
                    'pred_slope': float(pb), 'mean_abs_error': float(np.mean(np.abs(y))),
                    f'err_at_r{min(R_GRID)}': rng_e[0], f'err_at_r{max(R_GRID)}': rng_e[1]})
    return out


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {path}')


# ---------------------------------------------------------------- figures
RAMP = {4: '#84b9f3', 8: '#338ced', 16: '#1b64be', 32: '#0e3d7e'}       # ordinal blue ramp (N)
CAT = ['#257de0', '#f47230', '#00b894']                                  # categorical slots 1-3
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=.8)


def fig_sweep(rows, xkey, panel_vals, panel_key, xs, path, xlog, xlabel, sched='quadratic', samps=('euler', 'ddim')):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sim = [x for x in rows if x['source'] == 'sim' and x['schedule'] == sched and x[xkey] in xs
           and x[panel_key] in panel_vals]
    A = agg(sim, ['sampler', panel_key, 'steps', xkey])
    fig, axes = plt.subplots(len(samps), len(panel_vals), figsize=(3.6 * len(panel_vals), 2.9 * len(samps)),
                             sharex=True, squeeze=False)
    for i, samp in enumerate(samps):
        for j, pv in enumerate(panel_vals):
            ax = axes[i, j]; _style(ax)
            for N in STEPS:
                xv = [x for x in xs if (samp, pv, N, x) in A]
                m = np.array([A[(samp, pv, N, x)]['mean'] for x in xv])
                se = np.array([A[(samp, pv, N, x)]['se'] for x in xv])
                pr = np.array([A[(samp, pv, N, x)]['pred'] for x in xv])
                ax.errorbar(xv, m, yerr=2 * se, color=RAMP[N], marker='o', ms=4.5, lw=0, elinewidth=1.2,
                            capsize=0, label=f'N={N}', zorder=3)
                ax.plot(xv, pr, color=RAMP[N], lw=1.6, ls='--', zorder=2)
            if xlog:
                ax.set_xscale('log')
            ax.set_title(f'{samp}, {"s" if panel_key == "separation" else "r"} = {pv:g}',
                         fontsize=9, color=INK, loc='left')
            if j == 0:
                ax.set_ylabel('paired error\n(generated − anchor)', fontsize=8, color=INK2)
            if i == len(samps) - 1:
                ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=INK2, ls='--', lw=1.6)]
    l += ['closed-form prediction P(v_eff) − P(0)']
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f'wrote {path}')


def fig_collapse(rows, path):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, AX = plt.subplots(2, 3, figsize=(11, 7.2), squeeze=False)
    sim = [x for x in rows if x['source'] == 'sim' and x['schedule'] in SCHEDS]
    A = agg(sim, ['sampler', 'rare_weight', 'separation', 'schedule', 'steps'])
    L = {}
    for x in sim:
        L.setdefault((x['sampler'], x['rare_weight'], x['separation'], x['schedule'], x['steps']), x['pred_last'])
    for k in A:
        A[k]['last'] = L[k]
    groups = [('s ≤ 1.0', lambda s: s <= 1.0), ('1.0 < s ≤ 1.6', lambda s: 1.0 < s <= 1.6), ('s ≥ 2.0', lambda s: s >= 2.)]
    for row, (pk, plab) in enumerate([('pred', 'predicted (width):  P(v_eff) − P(0)'),
                                      ('last', 'predicted (last jump only)')]):
      for ax, samp in zip(AX[row], SAMPS):
        _style(ax)
        allv = []
        for (lab, f), col in zip(groups, CAT):
            pts = [(v[pk], v['mean']) for k, v in A.items() if k[0] == samp and f(k[2])]
            if pts:
                p, m = np.array(pts).T
                ax.scatter(p, m, s=16, color=col, alpha=.85, edgecolor='white', lw=.4, label=lab, zorder=3)
                allv += list(p) + list(m)
        lo, hi = min(allv + [0]), max(allv)
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls=':', zorder=1)
        ax.set_title(samp, fontsize=9, color=INK, loc='left')
        ax.set_xlabel(plab, fontsize=8, color=INK2)
        if samp == 'euler':
            ax.set_ylabel('measured paired error', fontsize=8, color=INK2)
    AX[0, 0].legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f'wrote {path}')


def fig_collapse_main(rows, path):
    """Main-text version: each solver family against the prediction that applies to it."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sim = [x for x in rows if x['source'] == 'sim' and x['schedule'] in SCHEDS]
    A = agg(sim, ['sampler', 'rare_weight', 'separation', 'schedule', 'steps'])
    L = {}
    for x in sim:
        L.setdefault((x['sampler'], x['rare_weight'], x['separation'], x['schedule'], x['steps']), x['pred_last'])
    groups = [('s ≤ 1.0', lambda s: s <= 1.0), ('1.0 < s ≤ 1.6', lambda s: 1.0 < s <= 1.6), ('s ≥ 2.0', lambda s: s >= 2.)]
    panels = [('euler', 'pred', 'Euler', 'predicted, width:  P(v_eff) − P(0)'),
              ('ddim', 'last', 'DDIM', 'predicted, last jump only'),
              ('dpm', 'last', 'DPM-Solver++(2M)', 'predicted, last jump only')]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, (samp, pk, title, xlab) in zip(axes, panels):
        _style(ax)
        allv = []
        for (lab, f), col in zip(groups, CAT):
            pts = [(v['pred'] if pk == 'pred' else L[k], v['mean']) for k, v in A.items() if k[0] == samp and f(k[2])]
            p, m = np.array(pts).T
            ax.scatter(p, m, s=16, color=col, alpha=.85, edgecolor='white', lw=.4, label=lab, zorder=3)
            allv += list(p) + list(m)
        lo, hi = min(allv), max(allv)
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls=':', zorder=1)
        ax.set_title(title, fontsize=9, color=INK, loc='left')
        ax.set_xlabel(xlab, fontsize=8, color=INK2)
    axes[0].set_ylabel('measured paired error', fontsize=8, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f'wrote {path}')


def fig_bands(rows, path):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sub = [x for x in rows if x['source'] == 'sim' and x['schedule'] in BANDS]
    A = agg(sub, ['sampler', 'separation', 'schedule'])
    fig, axes = plt.subplots(len(SAMPS), len(BAND_S), figsize=(10, 7.5), squeeze=False)
    xb = np.arange(len(BANDS)); w = .26
    LAST = {}
    for x in sub:
        LAST.setdefault((x['sampler'], x['separation'], x['schedule']), x['pred_last'])
    for i, samp in enumerate(SAMPS):
        for j, s in enumerate(BAND_S):
            ax = axes[i, j]; _style(ax)
            m = np.array([A[(samp, s, b)]['mean'] for b in BANDS])
            se = np.array([A[(samp, s, b)]['se'] for b in BANDS])
            pr = np.array([A[(samp, s, b)]['pred'] for b in BANDS])
            pl = np.array([LAST[(samp, s, b)] for b in BANDS])
            ax.bar(xb - w - .02, m, w, color=CAT[0], label='measured', yerr=2 * se,
                   error_kw=dict(ecolor=INK2, lw=1), zorder=3)
            ax.bar(xb, pr, w, color=CAT[1], label='predicted: width (v_eff)', zorder=3)
            ax.bar(xb + w + .02, pl, w, color=CAT[2], label='predicted: last jump', zorder=3)
            ax.set_xticks(xb, [b.replace('coarse_', 'coarse\n') for b in BANDS], fontsize=7.5)
            ax.set_title(f'{samp}, s = {s:g}, r = 0.02', fontsize=9, color=INK, loc='left')
            if j == 0:
                ax.set_ylabel('paired error', fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.02))
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f'wrote {path}')


# ---------------------------------------------------------------- main
def summary(rows, slopes):
    print('\n== anchor check: max flips (RK4 256 vs 512 steps) over all cases:',
          max(x['anchor_flips_vs_rk4_512'] for x in rows))
    for src in ('sim', 'dev_file'):
        for samp in SAMPS:
            g = [x for x in rows if x['source'] == src and x['sampler'] == samp and x['schedule'] in SCHEDS]
            if not g:
                continue
            m = np.array([x['paired_error'] for x in g]); p = np.array([x['pred_error'] for x in g])
            pl = np.array([x['pred_last'] for x in g])
            for lab, f in [('s<=1.2', lambda x: x['separation'] <= 1.2), ('s>=1.6', lambda x: x['separation'] >= 1.6)]:
                idx = np.array([f(x) for x in g])
                if idx.sum() < 3:
                    continue
                print(f'{src:>9} {samp:>5} {lab}: n={idx.sum():4d}  corr(pred, measured)={np.corrcoef(p[idx], m[idx])[0, 1]:.3f}'
                      f' |resid|={np.mean(np.abs(m[idx] - p[idx])):.4f}   corr(last, measured)={np.corrcoef(pl[idx], m[idx])[0, 1]:.3f}'
                      f' |resid|={np.mean(np.abs(m[idx] - pl[idx])):.4f}   mean|measured|={np.mean(np.abs(m[idx])):.4f}')
    print('\n== rarity slopes (paired error per decade of r), quadratic schedule')
    print(f'{"sampler":>6} {"s":>4} {"N":>3} {"slope":>9} {"±2se":>8} {"pred":>9} {"mean|err|":>9}')
    for x in slopes:
        if x['schedule'] == 'quadratic':
            print(f'{x["sampler"]:>6} {x["separation"]:>4g} {x["steps"]:>3d} {x["slope_per_decade_r"]:+9.4f} '
                  f'{2 * x["slope_se"]:8.4f} {x["pred_slope"]:+9.4f} {x["mean_abs_error"]:9.4f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--plots-only', action='store_true')
    a = ap.parse_args()
    runs_path = OUT / ('mechanism_runs_quick.csv' if a.quick else 'mechanism_runs.csv')
    if a.plots_only:
        import pandas as pd
        rows = pd.read_csv(runs_path).to_dict('records')
    else:
        jobs = build_jobs(a.quick)
        print(f'{len(jobs)} case-seeds; workers={a.workers}')
        with Pool(a.workers) as pool:
            rows = [r for rs in pool.imap_unordered(run_case, jobs) for r in rs]
        rows.sort(key=lambda x: (x['source'], x['rare_weight'], x['separation'], x['seed'], x['sampler'], x['schedule'], x['steps']))
        write_csv(rows, runs_path)
    slopes = rarity_slopes(rows)
    if not a.quick:
        write_csv(slopes, OUT / 'mechanism_slopes.csv')
    summary(rows, slopes)
    tag = '_quick' if a.quick else ''
    fig_sweep(rows, 'rare_weight', S_RARITY, 'separation', R_GRID, OUT / f'mech_rarity{tag}.png', True, 'rare weight r')
    fig_sweep(rows, 'separation', R_SEP, 'rare_weight', S_GRID, OUT / f'mech_separation{tag}.png', False, 'separation s')
    fig_collapse(rows, OUT / f'mech_collapse{tag}.png')
    fig_collapse_main(rows, OUT / f'mech_collapse_main{tag}.png')
    fig_bands(rows, OUT / f'mech_bands{tag}.png')


if __name__ == '__main__':
    main()

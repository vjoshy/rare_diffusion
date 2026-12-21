"""Experimental protocol of probability_based_allocation.tex (Section 6). Development cases only.

Schedules: uniform, quadratic, logvar, prob (absolute rule, alpha=0), prob_a{0.25,0.5,0.75} (safeguard).
Per-point rare-region hits are saved to results/prob_alloc_hits.npz for src.freeze_alpha.
Samplers: euler, ddim, dpm (DPM-Solver++(2M)), 1 score evaluation per step, from the same
5,000 fixed terminal draws.

Outcomes per run
  P_hat(v_j) and Delta(v_j) = P_hat(v_j) - P(v_j) at every node (exact closed-form P)
  primary: |Delta(0)| vs exact P(0); signed Delta(0); ratio P_hat(0)/P(0)
  secondary: paired error vs the RK4 512-step anchor on the same points (isolates discretization)
  global quality: covariance error vs the 50k reference, sliced W2 vs anchor endpoints (64 fixed dirs)
  max relative step, penultimate variance, score evaluations, wall time
Schedule comparisons (same sampler, same N, same terminal points), vs logvar and vs quadratic:
  signed: mean of D_m = 1_R(x^A) - 1_R(x^B), SE sd(D)/sqrt(M)
  absolute: |Delta_A(0)| - |Delta_B(0)| with exact P(0), paired bootstrap over terminal indices
  (multinomial on the 4 joint membership cells, 4,000 replicates), 95% percentile CI
DDIM/DPM check: -v_{N-1} P'(0) vs paired distortion where v_{N-1} <= 0.03 (small-step regime).

Usage:  python -m src.prob_alloc_experiment
"""
from pathlib import Path
import csv, json, time
import numpy as np
from src.starter import rare_region
from src.sweep import load_case, SCHEDULES
from src.samplers import SAMPLERS, nfe, rk4_sample
from src.prob_alloc import P, dP, make_grid, check_grid, self_test, log_grid

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
STEPS = [2, 4, 8, 16, 32, 64, 128]
ALPHAS = [0., .25, .5, .75]
SCHEDS = ['uniform', 'quadratic', 'logvar'] + ['prob' if a == 0 else f'prob_a{a:g}' for a in ALPHAS]
COLORS = {'uniform': '#1f6feb', 'quadratic': '#d1242f', 'logvar': '#8250df', 'prob': '#7fd8b6',
          'prob_a0.25': '#2fbf8a', 'prob_a0.5': '#00a37a', 'prob_a0.75': '#0b5d45'}
STY = {'uniform': ':', 'quadratic': '--', 'logvar': '-', 'prob': '-', 'prob_a0.25': '-', 'prob_a0.5': '-', 'prob_a0.75': '-'}
MK = {'uniform': 'o', 'quadratic': 's', 'logvar': 'D', 'prob': '^', 'prob_a0.25': '<', 'prob_a0.5': 'v', 'prob_a0.75': '>'}


def dev_cases():
    return [c for c in json.loads((ROOT / 'data/manifest.json').read_text())['cases'] if c['split'] == 'development']


def grid_for(sched, N, r, s, b, V):
    if sched in ('uniform', 'quadratic'):
        return V * SCHEDULES[sched](np.linspace(1, 0, N + 1))
    if sched == 'logvar':
        return log_grid(N, V, b)
    alpha = 0. if sched == 'prob' else float(sched.split('_a')[1])
    return make_grid(r, s, N, alpha, b, V)


def sliced_w2(x, y, dirs):
    px, py = np.sort(x @ dirs.T, axis=0), np.sort(y @ dirs.T, axis=0)
    return float(np.sqrt(np.mean((px - py) ** 2)))


def boot_absdiff(hA, hB, P0, rng, n_boot=4000):
    M = len(hA)
    cells = np.array([np.sum(hA & hB), np.sum(hA & ~hB), np.sum(~hA & hB), np.sum(~hA & ~hB)])
    cnt = rng.multinomial(M, cells / M, size=n_boot)
    pA, pB = (cnt[:, 0] + cnt[:, 1]) / M, (cnt[:, 0] + cnt[:, 2]) / M
    stat = np.abs(pA - P0) - np.abs(pB - P0)
    est = abs(hA.mean() - P0) - abs(hB.mean() - P0)
    lo, hi = np.percentile(stat, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def write_csv(rows, path):
    with open(path, 'w', newline='') as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {path}')


def run():
    st = self_test()
    print('self-test (P vs MC z, P\' FD rel err, cumulative-variation quadrature rel err):')
    for r in st:
        print(f"  r={r['r']} s={r['s']} turning={r['turning_point']} P0={r['P0']:.5f} MC z<={r['max_MC_z']:.2f} "
              f"FD {r['dP_fd_rel_err']:.1e} quad {r['cumvar_vs_quadrature_rel_err']:.1e}")
    runs, nodes, pairs, grids = [], [], [], []
    saved = {}
    rng = np.random.default_rng(940)
    dirs = rng.normal(size=(64, 2)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for c in dev_cases():
        t0 = time.time()
        d = load_case(c)
        means, weights, b, V = d['means'], d['weights'], float(d['base_variance']), float(d['terminal_variance'])
        r, s = c['rare_weight'], c['separation']
        assert np.allclose(means, [[-s, 0], [s, 0], [0, s]]) and np.allclose(weights, [(1 - r) / 2, (1 - r) / 2, r])
        Pfn = (lambda v: P(v, r, s, b))
        P0, dP0 = float(Pfn(0.)), float(dP(0., r, s, b))
        T0, ref = d['terminal'], d['reference']
        ref_cov = np.cov(ref.T)
        x_anchor = rk4_sample(T0, V * np.linspace(1, 0, 513) ** 2, means, weights, b)
        a_hit = rare_region(x_anchor, means)
        M = len(T0)
        saved[f"{c['name']}|anchor"] = a_hit
        saved[f"{c['name']}|P0"] = np.array(P(0., r, s, b))
        meta = {'case': c['name'], 'rare_weight': r, 'separation': s, 'seed': c['seed']}
        hits = {}
        for N in STEPS:
            gs = {sc: grid_for(sc, N, r, s, b, V) for sc in SCHEDS}
            if c['seed'] == 940:
                for sc in SCHEDS:
                    if sc.startswith('prob'):
                        a = 0. if sc == 'prob' else float(sc.split('_a')[1])
                        grids.append({'rare_weight': r, 'separation': s, 'schedule': sc, 'steps': N,
                                      **check_grid(gs[sc], r, s, N, a, b, V)})
            for name, fn in SAMPLERS.items():
                for sc, g in gs.items():
                    traj = []
                    t1 = time.perf_counter()
                    gen = fn(T0, g, means, weights, b, traj=traj)
                    wall = time.perf_counter() - t1
                    hit = rare_region(gen, means)
                    hits[(name, sc, N)] = hit
                    saved[f"{c['name']}|{name}|{sc}|{N}"] = hit
                    ph = float(hit.mean())
                    se = float(np.sqrt(ph * (1 - ph) / M))
                    Z = hit.astype(float) - a_hit
                    rel = -np.diff(g) / (b + g[:-1])
                    node_D = []
                    for j, x in enumerate([T0] + traj):
                        pj = float(rare_region(x, means).mean())
                        node_D.append(pj - float(Pfn(g[j])))
                        nodes.append({**meta, 'sampler': name, 'schedule': sc, 'steps': N, 'j': j, 'v': float(g[j]),
                                      'P_exact': float(Pfn(g[j])), 'P_hat': pj, 'Delta': pj - float(Pfn(g[j]))})
                    runs.append({**meta, 'sampler': name, 'schedule': sc, 'steps': N, 'nfe': nfe(name, N),
                                 'P0_exact': P0, 'P_hat0': ph, 'Delta0': ph - P0, 'abs_Delta0': abs(ph - P0), 'Delta0_se': se,
                                 'ratio0': ph / P0, 'Delta_V': node_D[0],
                                 'max_abs_Delta_interior': float(np.max(np.abs(node_D[1:-1]))) if N > 1 else 0.,
                                 'paired_err': float(Z.mean()), 'paired_se': float(Z.std(ddof=1) / np.sqrt(M)),
                                 'flips_in': int(np.sum(hit & ~a_hit)), 'flips_out': int(np.sum(~hit & a_hit)),
                                 'cov_err_fro': float(np.linalg.norm(np.cov(gen.T) - ref_cov)),
                                 'sliced_w2_vs_anchor': sliced_w2(gen, x_anchor, dirs),
                                 'max_rel_step': float(rel.max()), 'v_penultimate': float(g[-2]),
                                 'ddim_small_step_pred': -float(g[-2]) * dP0, 'wall_s': wall})
            for name in SAMPLERS:
                for sc in SCHEDS[3:] + ['logvar']:
                    for base in ['logvar', 'quadratic']:
                        if sc == base:
                            continue
                        hA, hB = hits[(name, sc, N)], hits[(name, base, N)]
                        D = hA.astype(float) - hB
                        est, lo, hi = boot_absdiff(hA, hB, P0, rng)
                        pairs.append({**meta, 'sampler': name, 'schedule': sc, 'baseline': base, 'steps': N,
                                      'signed_diff': float(D.mean()), 'signed_diff_se': float(D.std(ddof=1) / np.sqrt(M)),
                                      'absdiff': est, 'absdiff_lo': lo, 'absdiff_hi': hi})
        print(f"{c['name']}: {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / 'prob_alloc_hits.npz', **saved)
    write_csv(runs, OUT / 'prob_alloc_runs.csv')
    write_csv(nodes, OUT / 'prob_alloc_nodes.csv')
    write_csv(pairs, OUT / 'prob_alloc_pairs.csv')
    write_csv(grids, OUT / 'prob_alloc_grids.csv')
    report(runs, pairs, grids)


# ---------------------------------------------------------------- reporting
def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def report(runs, pairs, grids):
    print(f"\nGrid checks: {sum(g['ok'] in (True, 'True') for g in grids)}/{len(grids)} ok; "
          f"max |H(u_i)-i/N| {max(float(g['max_H_err']) for g in grids):.1e}")
    cells = sorted({(r['rare_weight'], r['separation']) for r in runs})
    for key, lab in [('abs_Delta0', '|Delta(0)| vs exact P(0)'), ('paired_err', 'signed paired error vs RK4 anchor')]:
        print(f'\nMean {lab} over 3 seeds')
        for cell in cells:
            print(f'\n  weight {cell[0]:.0%}, separation {cell[1]}')
            print('  ' + f"{'sampler':7s}{'schedule':12s}" + ''.join(f'{N:>9d}' for N in STEPS))
            for name in SAMPLERS:
                for sc in SCHEDS:
                    line = f'  {name:7s}{sc:12s}'
                    for N in STEPS:
                        sel = [r for r in runs if (r['rare_weight'], r['separation']) == cell and r['sampler'] == name
                               and r['schedule'] == sc and r['steps'] == N]
                        line += f"{np.mean([r[key] for r in sel]):+9.4f}"
                    print(line)
    print('\nPaired comparison with log grid (same sampler, N, points). Count of (case, N) where the schedule has '
          'significantly LOWER / HIGHER |Delta(0)| (bootstrap 95% CI excludes 0)')
    print(f"  {'sampler':7s}{'schedule':12s}{'better':>8s}{'worse':>8s}{'n.s.':>7s}{'of':>5s}   mean absdiff   mean signed diff")
    for name in SAMPLERS:
        for sc in SCHEDS[3:]:
            sel = [p for p in pairs if p['sampler'] == name and p['schedule'] == sc and p['baseline'] == 'logvar']
            better = sum(p['absdiff_hi'] < 0 for p in sel)
            worse = sum(p['absdiff_lo'] > 0 for p in sel)
            print(f"  {name:7s}{sc:12s}{better:8d}{worse:8d}{len(sel) - better - worse:7d}{len(sel):5d}   "
                  f"{np.mean([p['absdiff'] for p in sel]):+.5f}        {np.mean([p['signed_diff'] for p in sel]):+.5f}")
    print('\nSame, by step budget (all samplers and cases; better/worse out of n)')
    for sc in SCHEDS[3:]:
        line = f'  {sc:12s}'
        for N in STEPS:
            sel = [p for p in pairs if p['schedule'] == sc and p['baseline'] == 'logvar' and p['steps'] == N
                   and p['sampler'] in SAMPLERS]
            line += (f"  N{N}: {sum(p['absdiff_hi'] < 0 for p in sel):2d}/{sum(p['absdiff_lo'] > 0 for p in sel):2d}"
                     f" of {len(sel)}")
        print(line)
    print('\nGlobal quality (mean over cases and N<=32): covariance error / sliced W2 vs anchor; max relative step')
    for name in SAMPLERS:
        line = f'  {name:7s}'
        for sc in SCHEDS:
            sel = [r for r in runs if r['sampler'] == name and r['schedule'] == sc and r['steps'] <= 32]
            line += f"  {sc}: {np.mean([r['cov_err_fro'] for r in sel]):.3f}/{np.mean([r['sliced_w2_vs_anchor'] for r in sel]):.4f}"
        print(line)
    print('  max relative step (max over cases) at N=4 / 16: ' + ', '.join(
        f"{sc} {max(r['max_rel_step'] for r in runs if r['schedule'] == sc and r['steps'] == 4):.2f}/"
        f"{max(r['max_rel_step'] for r in runs if r['schedule'] == sc and r['steps'] == 16):.2f}" for sc in SCHEDS))
    print('\nDDIM/DPM small-step check where v_{N-1} <= 0.03: predicted -v_{N-1} P\'(0) vs paired error (whole trajectory)')
    for name in ['ddim', 'dpm']:
        sel = [r for r in runs if r['sampler'] == name and r['v_penultimate'] <= .03]
        if sel:
            p, o = np.array([r['ddim_small_step_pred'] for r in sel]), np.array([r['paired_err'] for r in sel])
            print(f'  {name}: n={len(sel)}, corr {np.corrcoef(p, o)[0, 1]:.3f}, mean pred {p.mean():+.5f}, '
                  f'mean obs {o.mean():+.5f}, sign agreement {np.mean(np.sign(p) == np.sign(o)):.2f}')
    print(f"\nWall time per sampling run (5,000 points): median {np.median([r['wall_s'] for r in runs]) * 1e3:.0f} ms; "
          f"grid construction needs no score evaluations")
    plots(runs)


def plots(runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cells = sorted({(r['rare_weight'], r['separation']) for r in runs})
    for key, se_key, ylab, fname, logy in [('abs_Delta0', 'Delta0_se', '|P̂(0) − P(0)|  (exact P)', 'prob_alloc_dev.png', True),
                                           ('paired_err', 'paired_se', 'generated − RK4 anchor (same points)',
                                            'prob_alloc_dev_paired.png', False)]:
        fig, axes = plt.subplots(len(SAMPLERS), len(cells), figsize=(4.8 * len(cells), 3.4 * len(SAMPLERS)),
                                 squeeze=False, sharex='row')
        for i, name in enumerate(SAMPLERS):
            for j, cell in enumerate(cells):
                ax = axes[i, j]
                for sc in SCHEDS:
                    pts = []
                    for N in STEPS:
                        sel = [r for r in runs if (r['rare_weight'], r['separation']) == cell and r['sampler'] == name
                               and r['schedule'] == sc and r['steps'] == N]
                        pts.append((sel[0]['nfe'], np.mean([r[key] for r in sel]),
                                    np.sqrt(np.sum([r[se_key] ** 2 for r in sel])) / len(sel)))
                    x, y, se = map(np.array, zip(*pts))
                    ax.errorbar(x, y, yerr=None if logy else 1.96 * se, color=COLORS[sc], ls=STY[sc], marker=MK[sc],
                                ms=3.5, lw=1.3, capsize=2, alpha=.9)
                if logy:
                    ref = np.mean([r['Delta0_se'] for r in runs if (r['rare_weight'], r['separation']) == cell])
                    ax.axhline(ref / np.sqrt(3), color='#999', lw=.8, ls='--')
                    ax.set_yscale('log')
                else:
                    ax.axhline(0, color='k', lw=.8)
                ax.set_xscale('log', base=2)
                ax.grid(alpha=.2)
                ax.set_title(f'{name} — weight {cell[0]:.0%}, sep {cell[1]}', fontsize=9)
                if j == 0:
                    ax.set_ylabel(ylab, fontsize=8)
                if i == len(SAMPLERS) - 1:
                    ax.set_xlabel('score evaluations per sample')
        handles = [Line2D([], [], color=COLORS[sc], ls=STY[sc], marker=MK[sc], label=sc) for sc in SCHEDS]
        fig.legend(handles=handles, loc='lower center', ncol=len(SCHEDS), fontsize=8)
        fig.tight_layout(rect=(0, .03, 1, 1))
        fig.savefig(OUT / fname, dpi=140)
        plt.close(fig)
        print(f'wrote {OUT / fname}')
    # grid placement
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    b, V = .35 ** 2, 16.
    for ax, s in zip(axes, [.8, 2.]):
        for k, sc in enumerate(SCHEDS):
            g = grid_for(sc, 16, .02, s, b, V)
            ax.plot(g, np.full_like(g, k), '|', color=COLORS[sc], ms=12, mew=1.5)
        vv = np.geomspace(1e-4, V, 400)
        ax2 = ax.twinx()
        ax2.plot(vv, np.abs(dP(vv, .02, s, b)), color='#444', lw=1, ls='--')
        ax2.set_ylabel("|P'(v)| (dashed)", fontsize=8)
        ax.set_yticks(range(len(SCHEDS))); ax.set_yticklabels(SCHEDS, fontsize=8)
        ax.set_xscale('symlog', linthresh=1e-2); ax.set_xlabel('variance node v (symlog)')
        ax.set_title(f'16-step grids, weight 2%, separation {s}', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'prob_alloc_grids.png', dpi=140)
    plt.close(fig)
    print(f"wrote {OUT / 'prob_alloc_grids.png'}")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'report':
        report(read_csv(OUT / 'prob_alloc_runs.csv'), read_csv(OUT / 'prob_alloc_pairs.csv'),
               read_csv(OUT / 'prob_alloc_grids.csv'))
    else:
        run()

"""E10 -- Frozen evaluation on the reserved final cases. THIS IS THE ONLY SCRIPT THAT OPENS data/final OUTCOMES.

Before opening any final file it checks that results/frozen_settings.json, the preregistration and every file
in its code_sha256 list are committed and unchanged, and it logs the access (results/final_access.json).
Every setting comes from frozen_settings.json; every pass/fail rule is P1-P7 of
results/e6_preregistration.md, implemented literally below. Nothing here is tuned on final outcomes.

Core (exact score; preregistered)
  6 final files: (r, s) = (0.04, 1.4) and (0.01, 2.8), seeds 940-942.
  Samplers euler / ddim / dpm; schedules uniform / quadratic / logvar / frozen; N in {4, 8, 16, 32};
  1 score evaluation per step. Anchor: RK4, quadratic grid, 512 steps, same terminal points.
  Per run: P_hat(0), Delta(0) vs closed-form P(0), |Delta(0)|, paired error vs anchor (+SE), sliced W2 vs
  anchor endpoints (64 fixed directions), covariance error vs reference, energy distance and MMD (h = 0.35)
  to the first 20,000 reference points with the frozen exact-sampling floor.
  Primary (frozen alpha vs logvar): mean over (seed, N) of |Delta_alpha| - |Delta_logvar|, 95% CI from a
  terminal-index bootstrap per file (2,000 reps), per sampler and pooled, per final case.
Secondary (descriptive; declared before final data were read; no pass/fail): --learned repeats the
  comparison with networks trained on each final file's train points by the frozen recipe
  (python -m src.score_net --final) and reports the allocation statistic and the E9 decomposition.

Outputs  results/final_runs.csv, results/final_hits.npz, results/final_predictions.csv,
         results/final_summary.json, results/final_main.png, results/final_allocation.png
         (--learned: results/final_learned_runs.csv, results/final_learned_hits.npz,
          results/final_learned_summary.json)
Usage    python -m src.e10_final [--workers 6]          then, optionally,
         python -m src.score_net --final && python -m src.e10_final --learned
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import argparse, csv, datetime, hashlib, json, subprocess, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
FS = OUT / 'frozen_settings.json'
FINAL_PAIRS = [(.04, 1.4), (.01, 2.8)]
N_BOOT = 2000


# ---------------------------------------------------------------- integrity gate
def gate():
    f = json.loads(FS.read_text())
    pre = f['final_protocol']['preregistered_predictions']
    files = [str(FS.relative_to(ROOT)), pre['document'], pre['numbers'], 'src/e10_final.py'] + list(f['code_sha256'])
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    bad = [p for p, h in f['code_sha256'].items() if sha(p) != h]
    bad += [p for p, h in [(pre['document'], pre['document_sha256']), (pre['numbers'], pre['numbers_sha256'])] if sha(p) != h]
    if bad:
        raise SystemExit(f'frozen files changed since the freeze: {bad}')
    dirty = subprocess.run(['git', 'status', '--porcelain', '--'] + files, cwd=ROOT, capture_output=True, text=True).stdout
    if dirty.strip():
        raise SystemExit(f'frozen files are not committed:\n{dirty}')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return f, head


def log_access(head, what):
    p = OUT / 'final_access.json'
    log = json.loads(p.read_text()) if p.exists() else []
    log.append({'time': datetime.datetime.now().isoformat(timespec='seconds'), 'git_head': head, 'what': what})
    p.write_text(json.dumps(log, indent=2))


def final_cases():
    man = json.loads((ROOT / 'data/manifest.json').read_text())['cases']
    cs = [c for c in man if c['split'] == 'final']
    assert sorted({(c['rare_weight'], c['separation']) for c in cs}) == sorted(FINAL_PAIRS) and len(cs) == 6
    return cs


# ---------------------------------------------------------------- one final file
def run_file(job):
    c, scheds, samps, steps, learned = job
    import src.samplers as S
    from src.samplers import SAMPLERS, rk4_sample
    from src.starter import rare_region, score as exact_score
    from src.prob_alloc import P
    from src.prob_alloc_experiment import grid_for
    import src.quality as Q
    t0 = time.time()
    d = np.load(ROOT / 'data' / c['split'] / f"{c['name']}.npz")
    means, weights, b, V = d['means'], d['weights'], float(d['base_variance']), float(d['terminal_variance'])
    r, s = c['rare_weight'], c['separation']
    assert np.allclose(means, [[-s, 0], [s, 0], [0, s]]) and np.allclose(weights, [(1 - r) / 2, (1 - r) / 2, r])
    assert abs(b - .35 ** 2) < 1e-12 and abs(V - 16.) < 1e-12
    T0, ref = d['terminal'].astype(float), d['reference']
    M = len(T0)
    P0 = float(P(0., r, s, b))
    Q.REF = ref[:Q.N_REF].astype(float)
    ref_self = Q.self_terms(Q.REF)
    ref_cov = np.cov(ref.T)
    dirs = np.random.default_rng(940).normal(size=(64, 2)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rng = np.random.default_rng(np.random.SeedSequence([c['seed'], 55, int(r * 1000), int(s * 10)]))
    null = []
    for _ in range(Q.N_NULL):
        comp = rng.choice(3, size=M, p=weights)
        null.append(Q.distances(means[comp] + rng.normal(0, np.sqrt(b), (M, 2)), ref_self))
    null = np.array(null)
    floor = {'null_energy_mean': float(null[:, 0].mean()), 'null_energy_q95': float(np.quantile(null[:, 0], .95)),
             'null_mmd_mean': float(null[:, 1].mean()), 'null_mmd_q95': float(np.quantile(null[:, 1], .95))}
    ag = V * np.linspace(1, 0, 513) ** 2
    hits, rows = {}, []
    meta = {'case': c['name'], 'rare_weight': r, 'separation': s, 'seed': c['seed'], 'P0_exact': P0}
    if learned:
        from src.score_net import learned_score
        fn = learned_score(c['name'])
        S.score = exact_score
        hits['anchor_exact'] = rare_region(rk4_sample(T0, ag, means, weights, b), means)
        S.score = lambda x, v, *a: fn(x, v)
    try:
        xa = rk4_sample(T0, ag, means, weights, b)
        hits['anchor'] = rare_region(xa, means)
        e, k = Q.distances(xa, ref_self)
        rows.append({**meta, 'sampler': 'rk4_anchor', 'schedule': 'quadratic', 'steps': 512, 'nfe': 2048,
                     'P_hat0': float(hits['anchor'].mean()), 'energy': e, 'mmd': k, **floor})
        for samp in samps:
            for sc in scheds:
                for N in steps:
                    g = grid_for(sc, N, r, s, b, V)
                    x = SAMPLERS[samp](T0, g, means, weights, b)
                    fin = bool(np.all(np.isfinite(x)))
                    h = rare_region(x, means)
                    hits[f'{samp}|{sc}|{N}'] = h
                    dif = h.astype(float) - hits['anchor']
                    ph = float(h.mean())
                    e, k = Q.distances(x, ref_self) if fin else (np.nan, np.nan)
                    row = {**meta, 'sampler': samp, 'schedule': sc, 'steps': N, 'nfe': N, 'finite': fin,
                           'P_hat0': ph, 'Delta0': ph - P0, 'abs_Delta0': abs(ph - P0),
                           'Delta0_se': float(np.sqrt(ph * (1 - ph) / M)),
                           'paired_err': float(dif.mean()), 'paired_se': float(dif.std(ddof=1) / np.sqrt(M)),
                           'flips_in': int(np.sum(h & ~hits['anchor'])), 'flips_out': int(np.sum(~h & hits['anchor'])),
                           'energy': e, 'mmd': k, **floor}
                    if fin:
                        px, py = np.sort(x @ dirs.T, axis=0), np.sort(xa @ dirs.T, axis=0)
                        row['sliced_w2_vs_anchor'] = float(np.sqrt(np.mean((px - py) ** 2)))
                        row['cov_err_fro'] = float(np.linalg.norm(np.cov(x.T) - ref_cov))
                    rows.append(row)
    finally:
        S.score = exact_score
    print(f"{c['name']}{' (learned score)' if learned else ''}: {time.time() - t0:.0f}s", flush=True)
    return c['name'], rows, hits


# ---------------------------------------------------------------- primary statistic
def primary(df, hits, fr, base, samps, steps, rng):
    """Per final (r, s): mean over (seed, N) of |Delta_fr| - |Delta_base| per sampler and pooled, with a
    terminal-index bootstrap per file shared across samplers / schedules / N."""
    out = {}
    for (r, s), g in df[df.sampler.isin(samps)].groupby(['rare_weight', 'separation']):
        est, reps = {}, {}
        for case in sorted(g.case.unique()):
            P0 = float(g[g.case == case].P0_exact.iloc[0])
            H = hits[case]
            M = len(H['anchor'])
            W = np.random.default_rng(rng.integers(1 << 32)).multinomial(M, np.full(M, 1 / M), size=N_BOOT) / M
            for samp in samps:
                for N in steps:
                    ha, hb = H[f'{samp}|{fr}|{N}'].astype(float), H[f'{samp}|{base}|{N}'].astype(float)
                    est.setdefault(samp, []).append(abs(ha.mean() - P0) - abs(hb.mean() - P0))
                    reps.setdefault(samp, []).append(np.abs(W @ ha - P0) - np.abs(W @ hb - P0))
        for samp in samps + ['all']:
            ss = samps if samp == 'all' else [samp]
            e = float(np.mean(sum((est[x] for x in ss), [])))
            rr = np.mean(np.stack(sum((reps[x] for x in ss), [])), 0)
            lo, hi = np.percentile(rr, [2.5, 97.5])
            out[(r, s, samp)] = (e, float(lo), float(hi))
    return out


# ---------------------------------------------------------------- preregistered predictions
def evaluate_predictions(df, prim, fr, steps):
    pred = pd.read_csv(OUT / 'e6_predictions.csv')
    g = df[df.sampler.isin(['euler', 'ddim', 'dpm'])].merge(
        pred[['rare_weight', 'separation', 'sampler', 'schedule', 'steps', 'pred_width', 'pred_last']],
        on=['rare_weight', 'separation', 'sampler', 'schedule', 'steps'], how='left', validate='many_to_one')
    assert g.pred_width.notna().all()
    g['z'] = g.paired_err / g.paired_se.where(g.paired_se > 0, np.inf)
    rows = []

    def add(pid, case, sampler, statistic, rule, value, ok):
        rows.append({'prediction': pid, 'case': case, 'sampler': sampler, 'statistic': statistic, 'rule': rule,
                     'value': value, 'pass': bool(ok)})

    A, B = (.04, 1.4), (.01, 2.8)
    sel = lambda rs, samp: g[(g.rare_weight == rs[0]) & (g.separation == rs[1]) & (g.sampler == samp)]
    tag = lambda rs: f'r={rs[0]:g}, s={rs[1]:g}'
    # P1
    for rs in (A, B):
        x = sel(rs, 'euler')
        n_bad = int((~x.finite | ((x.paired_err < 0) & (x.z < -2))).sum())
        add('P1', tag(rs), 'euler', 'cells with measured < 0 and z < -2 (or non-finite)', '= 0', n_bad, n_bad == 0)
    # P2
    x = sel(A, 'euler')
    res = x.paired_err - x.pred_width
    n_in = int((x.finite & (res >= -.010) & (res <= .035)).sum())
    add('P2', tag(A), 'euler', 'cells with measured - pred_width in [-0.010, 0.035]', f'>= 46 of {len(x)}', n_in, n_in >= 46)
    # P3
    x = sel(B, 'euler')
    x = x[x.steps <= 16]
    n_above = int((x.paired_err > x.pred_width + 2 * x.paired_se).sum())
    add('P3', tag(B), 'euler', 'cells (N <= 16) with measured > pred_width + 2 SE', f'>= {len(x) / 2:g} of {len(x)}',
        n_above, n_above >= len(x) / 2)
    # P4
    for rs, tol in ((A, .020), (B, .010)):
        for samp in ('ddim', 'dpm'):
            x = sel(rs, samp)
            n_in = int((x.finite & ((x.paired_err - x.pred_last).abs() <= tol)).sum())
            add('P4', tag(rs), samp, f'cells with |measured - pred_last| <= {tol}', f'>= 46 of {len(x)}', n_in, n_in >= 46)
    # P5
    for samp in ('ddim', 'dpm'):
        x = sel(B, samp)
        x = x[x.schedule.isin(['quadratic', 'logvar', fr]) & (x.steps >= 8)]
        mx = float(x.paired_err.abs().max())
        n_bad = int((x.paired_err.abs() > .002).sum())
        add('P5', tag(B), samp, f'cells with |measured| > 0.002 (max |measured| = {mx:.4f})', f'= 0 of {len(x)}',
            n_bad, n_bad == 0)
    # P6
    for rs in (A, B):
        for samp in ('euler', 'ddim', 'dpm'):
            m, lo, hi = prim[(rs[0], rs[1], samp)]
            add('P6a', tag(rs), samp, f'primary {m:+.5f} [{lo:+.5f}, {hi:+.5f}]: CI lower bound', '<= 0', lo, lo <= 0)
    m, lo, hi = prim[(A[0], A[1], 'euler')]
    add('P6b', tag(A), 'euler', f'primary {m:+.5f} [{lo:+.5f}, {hi:+.5f}]: CI upper bound', '< 0', hi, hi < 0)
    for samp in ('euler', 'ddim', 'dpm'):
        m, lo, hi = prim[(B[0], B[1], samp)]
        add('P6c', tag(B), samp, f'primary {m:+.5f} [{lo:+.5f}, {hi:+.5f}]: CI contains 0', 'lo <= 0 <= hi',
            m, lo <= 0 <= hi)
    # P7
    q = g[g.steps.isin(steps)].copy()
    q['e_ex'], q['m_ex'] = q.energy - q.null_energy_mean, q.mmd - q.null_mmd_mean
    for rs in (A, B):
        x = q[(q.rare_weight == rs[0]) & (q.separation == rs[1])]
        for key, lab in (('e_ex', 'energy'), ('m_ex', 'mmd')):
            f_, l_ = x[x.schedule == fr][key].mean(), x[x.schedule == 'logvar'][key].mean()
            ok = f_ <= l_ + .10 * abs(l_)
            add('P7a', tag(rs), 'all', f'mean {lab} excess: frozen {f_:.6f} vs logvar {l_:.6f} '
                f'({f_ / l_ - 1:+.1%})', '<= logvar + 10%', f_ / l_ - 1 if l_ != 0 else np.nan, ok)
    x = q[(q.rare_weight == A[0]) & (q.separation == A[1]) & (q.sampler == 'euler')]
    f_, l_ = x[x.schedule == fr].e_ex.mean(), x[x.schedule == 'logvar'].e_ex.mean()
    add('P7b', tag(A), 'euler', f'mean energy excess: frozen {f_:.6f} vs logvar {l_:.6f}', 'frozen > logvar',
        f_ - l_, f_ > l_)
    an = df[df.sampler == 'rk4_anchor']
    n_ok = int(((an.energy <= an.null_energy_q95) & (an.mmd <= an.null_mmd_q95)).sum())
    add('P7c', 'both', 'rk4 anchor', 'files with anchor energy and MMD below the floor 95th percentile', '= 6 of 6',
        n_ok, n_ok == 6)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
INK2, GRID = '#666666', '#e6e6e6'
SAMP_TITLE = {'euler': 'Euler', 'ddim': 'DDIM', 'dpm': 'DPM-Solver++(2M)', 'all': 'all samplers'}


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)


def fig_main(df, steps):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from src.report_figures import schedules
    pred = pd.read_csv(OUT / 'e6_predictions.csv')
    fig, axes = plt.subplots(3, 2, figsize=(10, 8.2), sharex=True, squeeze=False)
    for i, samp in enumerate(['euler', 'ddim', 'dpm']):
        for j, (r, s) in enumerate(FINAL_PAIRS):
            ax = axes[i, j]; _style(ax); ax.axhline(0, color=INK2, lw=.8)
            pk = 'pred_width' if samp == 'euler' else 'pred_last'
            for sc, lab, col, ls, mk in schedules():
                d = df[(df.sampler == samp) & (df.schedule == sc) & (df.rare_weight == r) & (df.separation == s)]
                gg = d.groupby('steps').agg(m=('paired_err', 'mean'), v=('paired_se', lambda x: np.sum(x ** 2)),
                                            n=('paired_se', 'size'))
                ax.errorbar(gg.index, gg.m, yerr=1.96 * np.sqrt(gg.v) / gg.n, color=col, ls=ls, marker=mk, ms=4,
                            lw=1.8, elinewidth=1, capsize=0, label=lab, zorder=3)
                p = pred[(pred.sampler == samp) & (pred.schedule == sc) & (pred.rare_weight == r) & (pred.separation == s)]
                ax.plot(p.steps, p[pk], color=col, lw=1, ls=(0, (1, 1.5)), alpha=.8, zorder=2)
            ax.set_xscale('log', base=2); ax.set_xticks(steps, [str(n) for n in steps])
            ax.set_title(f'{SAMP_TITLE[samp]}  ·  r = {r:g}, s = {s:g}', fontsize=9, loc='left')
            if j == 0:
                ax.set_ylabel('paired error (generated − RK4 anchor)', fontsize=8, color=INK2)
            if i == 2:
                ax.set_xlabel('score evaluations', fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=1, ls=(0, (1, 1.5)))); l.append('preregistered prediction')
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(OUT / 'final_main.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'final_main.png'}")


def fig_allocation(prim):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    labs = ['euler', 'ddim', 'dpm', 'all']
    ys = np.arange(len(labs))[::-1]
    for ax, (r, s) in zip(axes, FINAL_PAIRS):
        _style(ax); ax.grid(axis='y', visible=False); ax.axvline(0, color=INK2, lw=1)
        for y, samp in zip(ys, labs):
            m, lo, hi = prim[(r, s, samp)]
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt='o', color='#257de0', ms=6, elinewidth=1.6, capsize=0)
        ax.set_yticks(ys, [SAMP_TITLE[x] for x in labs], fontsize=8.5)
        ax.set_xlabel('|error| with α = 0.75 minus |error| with log-variance', fontsize=8, color=INK2)
        ax.set_title(f'r = {r:g}, s = {s:g}', fontsize=9, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'final_allocation.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'final_allocation.png'}")


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)
    print(f'wrote {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--learned', action='store_true')
    a = ap.parse_args()
    f, head = gate()
    fp = f['final_protocol']
    fr, scheds, samps, steps = f['schedule_name'], fp['schedules'], fp['samplers'], fp['steps']
    cases = final_cases()
    tag = '_learned' if a.learned else ''
    if a.learned:
        missing = [c['name'] for c in cases if not (OUT / 'score_nets' / f"{c['name']}.pt").exists()]
        if missing:
            raise SystemExit(f'train final networks first (python -m src.score_net --final); missing {missing}')
    log_access(head, 'e10 secondary: learned score' if a.learned else 'e10 core: exact score')
    with Pool(a.workers) as pool:
        out = list(pool.imap_unordered(run_file, [(c, scheds, samps, steps, a.learned) for c in cases]))
    rows = [r for _, rs, _ in out for r in rs]
    hits = {n: h for n, _, h in out}
    write_csv(rows, OUT / f'final{tag}_runs.csv')
    np.savez_compressed(OUT / f'final{tag}_hits.npz', **{f'{n}|{k}': v for n, h in hits.items() for k, v in h.items()})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(20261218)
    prim = primary(df, hits, fr, 'logvar', samps, steps, rng)
    prim_q = primary(df, hits, fr, 'quadratic', samps, steps, rng)
    pd.set_option('display.width', 220, 'display.max_colwidth', 120)
    print('\nPrimary statistic per final case (frozen vs logvar | vs quadratic), mean over seeds and N, 95% CI')
    for k in prim:
        print(f'  r={k[0]:g} s={k[1]:g} {k[2]:5s}  vs logvar {prim[k][0]:+.5f} [{prim[k][1]:+.5f},{prim[k][2]:+.5f}]'
              f'   vs quadratic {prim_q[k][0]:+.5f} [{prim_q[k][1]:+.5f},{prim_q[k][2]:+.5f}]')
    g = df[df.sampler.isin(samps)]
    print('\n|Delta(0)| vs exact P(0) per case, sampler, schedule (mean of seeds) by N')
    print(g.pivot_table(index=['rare_weight', 'separation', 'sampler', 'schedule'], columns='steps',
                        values='abs_Delta0').round(4).to_string())
    print('\nPer seed: |Delta(0)| frozen minus logvar, mean over samplers and N')
    piv = g.pivot_table(index=['case', 'sampler', 'steps'], columns='schedule', values='abs_Delta0')
    print((piv[fr] - piv['logvar']).groupby(level='case').mean().round(5).to_string())
    summary = {'git_head': head, 'frozen_alpha': f['alpha'],
               'primary_vs_logvar': {f'r={k[0]:g},s={k[1]:g},{k[2]}': v for k, v in prim.items()},
               'primary_vs_quadratic': {f'r={k[0]:g},s={k[1]:g},{k[2]}': v for k, v in prim_q.items()}}
    if not a.learned:
        pr = evaluate_predictions(df, prim, fr, steps)
        pr.to_csv(OUT / 'final_predictions.csv', index=False)
        print('\nPREREGISTERED PREDICTIONS (P1-P7)')
        print(pr[['prediction', 'case', 'sampler', 'statistic', 'rule', 'value', 'pass']].to_string(index=False))
        print(f"\n{int(pr['pass'].sum())} of {len(pr)} checks pass; failed: "
              f"{sorted(set(pr.loc[~pr['pass'], 'prediction'])) or 'none'}")
        summary['predictions'] = pr.to_dict('records')
        fig_main(df, steps)
        fig_allocation(prim)
    else:
        ze = np.load(OUT / 'final_hits.npz')
        terms = []
        for n, h in hits.items():
            c = next(c for c in cases if c['name'] == n)
            P0 = float(df[df.case == n].P0_exact.iloc[0])
            h_ef = ze[f'{n}|anchor'].astype(float)
            assert np.array_equal(h_ef, h['anchor_exact'])
            Mpt = h['anchor'].astype(float) - h_ef
            for samp in samps:
                for sc in scheds:
                    for N in steps:
                        h_ec, h_lc = ze[f'{n}|{samp}|{sc}|{N}'].astype(float), h[f'{samp}|{sc}|{N}'].astype(float)
                        terms.append({'case': n, 'rare_weight': c['rare_weight'], 'separation': c['separation'],
                                      'sampler': samp, 'schedule': sc, 'steps': N, 'D': (h_ec - h_ef).mean(),
                                      'M': Mpt.mean(), 'I': ((h_lc - h_ec) - Mpt).mean(), 'S': h_ef.mean() - P0})
        t = pd.DataFrame(terms)
        t.to_csv(OUT / 'final_learned_terms.csv', index=False)
        print('\nE9-style decomposition on final files (mean |term|, N 4..32, all schedules)')
        print(t.assign(aD=t.D.abs(), aM=t.M.abs(), aI=t.I.abs(), aS=t.S.abs())
              .groupby(['rare_weight', 'separation', 'sampler'])[['aD', 'aM', 'aI', 'aS']].mean().round(4).to_string())
    (OUT / f'final{tag}_summary.json').write_text(json.dumps(summary, indent=2, default=float))
    print(f"wrote {OUT / f'final{tag}_summary.json'}")


if __name__ == '__main__':
    main()

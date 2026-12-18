"""E9 -- Separate what discretization and score learning contribute to the rare-region error.
Development cases only. No new sampling: uses the per-point rare-region hits saved by E4 (exact score)
and E8 (learned score), all from the same 5,000 terminal points per case.

For one (case, sampler, schedule, N), with indicators h[score, solve] for each terminal point:
    exact  score, coarse grid   h_ec   (E4)          exact  score, fine solve   h_ef   (RK4 quadratic 512)
    learned score, coarse grid  h_lc   (E8)          learned score, fine solve  h_lf   (E8)
the total error of the learned-score sampler against the exact rare-region probability splits exactly:
    mean(h_lc) - P(0) =  D + M + I + S,   with
    D = mean(h_ec - h_ef)                    discretization error with the exact score
    M = mean(h_lf - h_ef)                    score-learning error at convergence (fine solve)
    I = mean(h_lc - h_ec) - M                interaction: how the learning error changes on the coarse grid
                                             (= discretization error with the learned score minus D)
    S = mean(h_ef) - P(0)                    Monte Carlo noise of 5,000 terminal points (no D, no M)
Each of D, M, I is a mean of per-point paired differences, so its SE comes from the same points;
pooled summaries use a bootstrap over the 12 cases.

Also: the crossover budget per (cell, sampler, schedule) -- the smallest N in {2, ..., 128} at which
|D(N)| (exact score, E4) falls below |M| (learning error at convergence), i.e. beyond which extra steps
cannot reduce the error much because the learned score limits it (persistent: |D| stays below |M| for every
larger budget; NaN = not reached by N = 128); and a 2x2 table of overall quality
(energy / MMD excess over the E5 floor) for {exact, learned} x {coarse N, fine}.

Outputs  results/e9_terms.csv, results/e9_crossover.csv, results/e9_decomposition.png
Usage    python -m src.e9_decompose
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
SAMPS = ['euler', 'ddim', 'dpm']
NS = [4, 8, 16, 32]
ALL_NS = [2, 4, 8, 16, 32, 64, 128]


def load():
    f = json.loads((OUT / 'frozen_settings.json').read_text())
    scheds = f['final_protocol']['schedules']
    ze, zl = np.load(OUT / 'prob_alloc_hits.npz'), np.load(OUT / 'e8_hits.npz')
    cases = sorted({k.split('|')[0] for k in zl.files})
    return f['schedule_name'], scheds, ze, zl, cases


def terms(fr, scheds, ze, zl, cases):
    rows = []
    for c in cases:
        P0 = float(ze[f'{c}|P0'])
        h_ef = ze[f'{c}|anchor'].astype(float)
        assert np.array_equal(h_ef, zl[f'{c}|anchor_exact']), 'E4 and E8 exact anchors differ'
        h_lf = zl[f'{c}|anchor_learned'].astype(float)
        r, s = float(c.split('_r')[1].split('_')[0]), float(c.split('_s')[1].split('_')[0])
        M_pt = h_lf - h_ef
        for samp in SAMPS:
            for sc in scheds:
                for N in NS:
                    h_ec = ze[f'{c}|{samp}|{sc}|{N}'].astype(float)
                    h_lc = zl[f'{c}|{samp}|{sc}|{N}'].astype(float)
                    D_pt, I_pt = h_ec - h_ef, (h_lc - h_ec) - M_pt
                    se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x)))
                    row = {'case': c, 'rare_weight': r, 'separation': s, 'sampler': samp, 'schedule': sc, 'steps': N,
                           'D': D_pt.mean(), 'D_se': se(D_pt), 'M': M_pt.mean(), 'M_se': se(M_pt),
                           'I': I_pt.mean(), 'I_se': se(I_pt), 'S': h_ef.mean() - P0,
                           'total': h_lc.mean() - P0, 'P0': P0}
                    assert abs(row['D'] + row['M'] + row['I'] + row['S'] - row['total']) < 1e-12
                    rows.append(row)
    return pd.DataFrame(rows)


def case_boot(df, col, rng, n=4000, fn=np.mean):
    per = df.groupby('case')[col].apply(fn)
    b = [per.loc[rng.choice(per.index, len(per))].mean() for _ in range(n)]
    return float(per.mean()), *map(float, np.percentile(b, [2.5, 97.5]))


def crossover(scheds, cases):
    runs = pd.read_csv(OUT / 'prob_alloc_runs.csv')
    tl = pd.DataFrame([{'case': c} for c in cases])
    zl = np.load(OUT / 'e8_hits.npz'); ze = np.load(OUT / 'prob_alloc_hits.npz')
    M = {c: float((zl[f'{c}|anchor_learned'].astype(float) - ze[f'{c}|anchor']).mean()) for c in cases}
    out = []
    for (r, s), g in runs[runs.schedule.isin(scheds)].groupby(['rare_weight', 'separation']):
        cs = sorted(g.case.unique())
        m_abs = abs(np.mean([M[c] for c in cs]))                    # learning error of the cell (mean of seeds)
        m_seed = np.mean([abs(M[c]) for c in cs])
        for (samp, sc), h in g.groupby(['sampler', 'schedule']):
            d = h.groupby('steps').paired_err.mean().reindex(ALL_NS)  # D(N), exact score, mean over seeds
            # persistent crossover: |D| stays below |M| at this N and every larger budget (DDIM / DPM
            # errors change sign at small N, so a single crossing can be spurious)
            below = [N for i, N in enumerate(ALL_NS) if all(abs(d.loc[n]) < m_seed for n in ALL_NS[i:])]
            out.append({'rare_weight': r, 'separation': s, 'sampler': samp, 'schedule': sc,
                        'abs_M_mean_of_seeds': m_seed, 'abs_mean_M': m_abs,
                        'crossover_N': min(below) if below else np.nan,
                        **{f'D_N{N}': d.loc[N] for N in ALL_NS}})
    return pd.DataFrame(out)


def quality_2x2():
    q = pd.read_csv(OUT / 'quality_runs.csv')
    e8 = pd.read_csv(OUT / 'e8_runs.csv')
    fl = q[q.sampler == 'rk4_anchor'].set_index('case')[['null_energy_mean', 'null_mmd_mean']]
    rows = []
    a_e = q[q.sampler == 'rk4_anchor']
    a_l = e8[e8.sampler == 'rk4_anchor_learned'].join(fl, on='case')
    a_e = a_e.drop(columns=['null_energy_mean', 'null_mmd_mean']).join(fl, on='case')
    for samp in SAMPS:
        for N in [8, 32]:
            ce = q[(q.sampler == samp) & (q.steps == N) & q.schedule.isin(['logvar'])]
            cl = e8[(e8.sampler == samp) & (e8.steps == N) & e8.schedule.isin(['logvar'])]
            rows.append({'sampler': samp, 'N': N, 'schedule': 'logvar',
                         'energy exact coarse': (ce.energy - ce.null_energy_mean).mean(),
                         'energy learned coarse': cl.energy_excess.mean(),
                         'mmd exact coarse': (ce.mmd - ce.null_mmd_mean).mean(),
                         'mmd learned coarse': cl.mmd_excess.mean()})
    t = pd.DataFrame(rows)
    fine = {'energy exact fine': (a_e.energy - a_e.null_energy_mean).mean(),
            'energy learned fine': (a_l.energy - a_l.null_energy_mean).mean(),
            'mmd exact fine': (a_e.mmd - a_e.null_mmd_mean).mean(),
            'mmd learned fine': (a_l.mmd - a_l.null_mmd_mean).mean()}
    return t, fine


# ---------------------------------------------------------------- figure
INK2, GRID = '#666666', '#e6e6e6'
SAMP_TITLE = {'euler': 'Euler', 'ddim': 'DDIM', 'dpm': 'DPM-Solver++(2M)'}
TERMS = [('D', 'discretization (exact score)', '#257de0'), ('M', 'score learning (converged)', '#f47230'),
         ('I', 'interaction', '#00b894')]


def figure(t, fr, rng):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seps = sorted(t.separation.unique())
    fig, axes = plt.subplots(len(SAMPS), len(seps), figsize=(10.5, 8), squeeze=False)
    w = .26
    for i, samp in enumerate(SAMPS):
        for j, s in enumerate(seps):
            ax = axes[i, j]
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, axis='y', color=GRID, lw=.6); ax.set_axisbelow(True)
            ax.axhline(0, color=INK2, lw=.8)
            sub = t[(t.sampler == samp) & (t.separation == s) & (t.schedule == fr)]
            se_mc = np.sqrt(sub.P0 * (1 - sub.P0) / 5000).mean()
            ax.axhspan(-2 * se_mc, 2 * se_mc, color='#ededed', lw=0, zorder=0,
                       label='±2 SE of P̂(0) with 5,000 points' if (i, j) == (0, 0) else None)
            for k, (col, lab, color) in enumerate(TERMS):
                ms, los, his = [], [], []
                for N in NS:
                    m, lo, hi = case_boot(sub[sub.steps == N], col, rng, n=1000)
                    ms.append(m); los.append(m - lo); his.append(hi - m)
                x = np.arange(len(NS)) + (k - 1) * w
                ax.bar(x, ms, w * .92, color=color, label=lab if (i, j) == (0, 0) else None, zorder=3,
                       yerr=[los, his], error_kw=dict(ecolor=INK2, lw=1))
            ax.set_xticks(range(len(NS)), [str(n) for n in NS])
            ax.set_title(f'{SAMP_TITLE[samp]}  ·  s = {s:g}', fontsize=9, loc='left')
            if j == 0:
                ax.set_ylabel('contribution to rare-region error', fontsize=8, color=INK2)
            if i == len(SAMPS) - 1:
                ax.set_xlabel('score evaluations', fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(OUT / 'e9_decomposition.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'e9_decomposition.png'}")


def main():
    fr, scheds, ze, zl, cases = load()
    t = terms(fr, scheds, ze, zl, cases)
    t.to_csv(OUT / 'e9_terms.csv', index=False)
    print(f"wrote {OUT / 'e9_terms.csv'}  ({len(t)} rows; D + M + I + S = total checked exactly in every row)")
    rng = np.random.default_rng(940)
    pd.set_option('display.width', 200)

    print('\n(1) Mean |term| by sampler and separation, all 4 frozen-protocol schedules, N in 4..32')
    a = t.assign(aD=t.D.abs(), aM=t.M.abs(), aI=t.I.abs(), aS=t.S.abs(), aT=t.total.abs())
    print(a.groupby(['sampler', 'separation'])[['aD', 'aM', 'aI', 'aS', 'aT']].mean().round(4).to_string())

    print(f'\n(2) Signed means with 95% CI (bootstrap over 12 cases), schedule {fr}, pooled over N 4..32')
    for samp in SAMPS:
        for s in sorted(t.separation.unique()):
            x = t[(t.sampler == samp) & (t.separation == s) & (t.schedule == fr)]
            line = f'  {samp:5s} s={s:g}: '
            for col in ['D', 'M', 'I']:
                m, lo, hi = case_boot(x, col, rng, n=2000)
                line += f'{col} {m:+.4f} [{lo:+.4f},{hi:+.4f}]  '
            print(line)

    print('\n(3) Share of cells where each term is significant (|term| > 3 SE), N in 4..32, all schedules')
    for col in ['D', 'M', 'I']:
        t[f'sig_{col}'] = t[col].abs() > 3 * t[f'{col}_se']
    print(t.groupby('sampler')[['sig_D', 'sig_M', 'sig_I']].mean().round(2).to_string())

    print('\n(4) Which term is larger: |D| vs |M| per cell (counts), by sampler and N')
    t['D_dominates'] = t.D.abs() > t.M.abs()
    print(t.groupby(['sampler', 'steps']).D_dominates.mean().unstack().round(2).to_string())

    cx = crossover(scheds, cases)
    cx.to_csv(OUT / 'e9_crossover.csv', index=False)
    print(f"\n(5) Crossover budget: smallest N (2..128) from which |D| stays below mean-of-seeds |M| (NaN = not by 128)  (wrote {OUT / 'e9_crossover.csv'})")
    print(cx.pivot_table(index=['rare_weight', 'separation', 'abs_M_mean_of_seeds'], columns=['sampler', 'schedule'],
                         values='crossover_N').to_string())

    q, fine = quality_2x2()
    print('\n(6) Overall quality, mean excess over the E5 floor: {exact, learned} x {coarse (logvar), fine (RK4 512)}')
    print(q.round(5).to_string(index=False))
    print('  fine: ' + ', '.join(f'{k} {v:.6f}' for k, v in fine.items()))
    figure(t, fr, rng)


if __name__ == '__main__':
    main()

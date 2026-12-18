"""Step 1: map exact-score rare-region error across all DEVELOPMENT cases.

Sweeps (rare weight x separation x seed) x step count x schedule using the
starter's exact score and Euler probability-flow ODE sampler. Never reads
data/final -- those cases stay frozen until the method is fixed.

Two error measures per row:
  error         generated - reference (50k independent draws). Includes Monte Carlo
                noise from the 5,000 terminal points; use it as the overall check.
  paired_error  generated - anchor, where the anchor is a fine solve (default:
                1024 quadratic steps) from the SAME terminal points. The sampler is a
                deterministic ODE with exact score and exact terminal draws, so the
                terminal-point noise cancels and this isolates discretization error.
                paired_se = sd(d_i)/sqrt(n), d_i = 1[rare at N] - 1[rare at anchor].

Outputs:
  results/sweep_dev.csv          one row per (case, schedule, steps)
  results/sweep_dev.png          error vs reference, one panel per (weight, separation)
  results/sweep_dev_paired.png   paired error vs anchor, same layout
  results/anchor_check.csv       (--anchor-check) is the anchor converged?

Usage:
  python -m src.sweep                       # default grid
  python -m src.sweep --steps 4 8 16 1024   # custom step counts
  python -m src.sweep --anchor-check        # also test 512 vs 1024 (and 2048) on the same points
"""
from pathlib import Path
import argparse, csv, json
import numpy as np
from src.starter import sample, rare_region, wilson

ROOT = Path(__file__).resolve().parent.parent  # project root (scripts live in src/)
SCHEDULES = {
    'uniform':   lambda u: u,
    'quadratic': lambda u: u ** 2,
}


def load_case(info):
    return np.load(ROOT / 'data' / info['split'] / f"{info['name']}.npz")


def solve_hits(d, sched, steps):
    """Rare-region indicator for each terminal point after `steps` Euler steps."""
    u = np.linspace(1, 0, steps + 1)
    grid = float(d['terminal_variance']) * SCHEDULES[sched](u)
    gen = sample(d['terminal'], grid, d['means'], d['weights'], float(d['base_variance']))
    return gen, rare_region(gen, d['means'])


def paired_stats(hit, anchor_hit):
    """Paired difference of rare-region frequency on the same terminal points."""
    dif = hit.astype(float) - anchor_hit.astype(float)
    n = len(dif)
    err = float(dif.mean())
    se = float(dif.std(ddof=1) / np.sqrt(n))
    return {'paired_error': err, 'paired_se': se,
            'paired_z': err / se if se > 0 else 0.0,
            'flips_into_rare': int(np.sum(hit & ~anchor_hit)),
            'flips_out_of_rare': int(np.sum(~hit & anchor_hit))}


def run_case(info, steps_list, schedules, anchor):
    d = load_case(info)
    means = d['means']
    reference = d['reference']
    ref_hit = rare_region(reference, means)
    ref_p, n_ref = float(ref_hit.mean()), len(ref_hit)
    ref_cov = np.cov(reference.T)
    ref_mean = reference.mean(0)
    anchor_sched, anchor_steps = anchor
    _, anchor_hit = solve_hits(d, anchor_sched, anchor_steps)

    rows = []
    for sched in schedules:
        for steps in steps_list:
            gen, hit = solve_hits(d, sched, steps)
            p, n = float(hit.mean()), len(hit)
            # SE of (generated - reference) frequency; the two samples are independent.
            se_diff = float(np.sqrt(p * (1 - p) / n + ref_p * (1 - ref_p) / n_ref))
            lo, hi = wilson(int(hit.sum()), n)
            rows.append({
                'case': info['name'], 'rare_weight': info['rare_weight'],
                'separation': info['separation'], 'seed': info['seed'],
                'schedule': sched, 'steps': steps,
                'rare_prob': p, 'ref_prob': ref_p,
                'error': p - ref_p, 'rel_error': (p - ref_p) / ref_p,
                'se_diff': se_diff, 'z': (p - ref_p) / se_diff,
                'anchor_prob': float(anchor_hit.mean()),
                **paired_stats(hit, anchor_hit),
                'gen_wilson_lo': lo, 'gen_wilson_hi': hi,
                'mean_err_l2': float(np.linalg.norm(gen.mean(0) - ref_mean)),
                'cov_err_fro': float(np.linalg.norm(np.cov(gen.T) - ref_cov)),
                'finite': bool(np.isfinite(gen).all()),
            })
    return rows


def anchor_check(cases, schedules, path, levels=(512, 1024, 2048)):
    """Is the anchor converged? Compare successive fine solves on the same points."""
    rows = []
    for c in cases:
        d = load_case(c)
        hits = {(s, n): solve_hits(d, s, n)[1] for s in schedules for n in levels}
        pairs = [((s, a), (s, b)) for s in schedules for a, b in zip(levels[:-1], levels[1:])]
        pairs += [(('uniform', n), ('quadratic', n)) for n in levels
                  if {'uniform', 'quadratic'} <= set(schedules)]
        for x, y in pairs:
            rows.append({'case': c['name'], 'rare_weight': c['rare_weight'],
                         'separation': c['separation'], 'seed': c['seed'],
                         'compare': f'{x[0]}{x[1]} - {y[0]}{y[1]}',
                         **paired_stats(hits[x], hits[y])})
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\nAnchor check (paired, same 5,000 terminal points) -> {path}')
    print(f"  {'case':34s} {'compare':34s} {'diff':>9s} {'se':>8s} {'in':>4s} {'out':>4s}")
    for r in rows:
        print(f"  {r['case']:34s} {r['compare']:34s} {r['paired_error']:+9.5f} "
              f"{r['paired_se']:8.5f} {r['flips_into_rare']:4d} {r['flips_out_of_rare']:4d}")
    worst = max(rows, key=lambda r: abs(r['paired_error']))
    print(f"  largest |diff|: {worst['paired_error']:+.5f} ({worst['case']}, {worst['compare']})")
    return rows


def plot(rows, path, ykey='error', sekey='se_diff', ylabel='generated − reference'):
    """One panel per (weight, separation); one line per seed and schedule, bars = 95% CI. No in-figure title:
    captions belong in the report. Colours / line styles match the other report figures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
    style = {'uniform': ('#f2a600', ':', '^'), 'quadratic': ('#00b894', '--', 's')}
    weights = sorted({r['rare_weight'] for r in rows})
    seps = sorted({r['separation'] for r in rows})
    fig, axes = plt.subplots(len(weights), len(seps), figsize=(5 * len(seps), 3.6 * len(weights)),
                             sharex=True, squeeze=False)
    for i, w in enumerate(weights):
        for j, s in enumerate(seps):
            ax = axes[i, j]
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            for sp in ('left', 'bottom'):
                ax.spines[sp].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.grid(True, color=GRID, lw=.6)
            ax.set_axisbelow(True)
            cell = [r for r in rows if r['rare_weight'] == w and r['separation'] == s]
            first_seed = min(r['seed'] for r in cell)
            for sched, (col, ls, mk) in style.items():
                for seed in sorted({r['seed'] for r in cell}):
                    pts = sorted((r['steps'], r[ykey], r[sekey]) for r in cell
                                 if r['schedule'] == sched and r['seed'] == seed)
                    if not pts:
                        continue
                    x, y, se = map(np.array, zip(*pts))
                    ax.errorbar(x, y, yerr=1.96 * se, color=col, ls=ls, marker=mk, ms=3.5, lw=1.4, alpha=.8,
                                elinewidth=1, capsize=0, label=sched if seed == first_seed else None, zorder=3)
            ref_p = np.mean([r['ref_prob'] for r in cell])
            ax.axhline(0, color=INK2, lw=.8)
            ax.set_xscale('log', base=2)
            ax.set_title(f'r = {w:g}, s = {s:g}  ·  reference P ≈ {ref_p:.3f}', fontsize=9, color=INK, loc='left')
            if i == len(weights) - 1:
                ax.set_xlabel('score evaluations (Euler steps)', fontsize=8, color=INK2)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(h), frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def summarize(rows, steps_list):
    cells = sorted({(r['rare_weight'], r['separation']) for r in rows})
    for key, zkey, what in [('error', 'z', 'generated − reference'),
                            ('paired_error', 'paired_z', 'generated − anchor, same points')]:
        print(f'\nMean {key} across seeds ({what}); [max |z| across seeds]')
        for sched in SCHEDULES:
            if not any(r['schedule'] == sched for r in rows):
                continue
            print(f'\n  schedule = {sched}')
            print('  ' + 'weight  sep  ' + ''.join(f'{s:>16d}' for s in steps_list))
            for w, s in cells:
                line = f'  {w:5.0%}  {s:4.1f} '
                for st in steps_list:
                    sel = [r for r in rows if r['rare_weight'] == w and r['separation'] == s
                           and r['schedule'] == sched and r['steps'] == st]
                    e = np.mean([r[key] for r in sel])
                    zmax = max(abs(r[zkey]) for r in sel)
                    line += f'{e:+9.4f} [{zmax:4.1f}]'
                print(line)
    fine = max(steps_list)
    bad = [r for r in rows if r['steps'] == fine and abs(r['z']) > 2.5]
    print(f'\nConvergence check at {fine} steps: '
          + ('all |z| <= 2.5, i.e. consistent with Monte Carlo noise.' if not bad else
             f'{len(bad)} run(s) still have |z| > 2.5: ' + ', '.join(f"{r['case']}/{r['schedule']}" for r in bad)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, nargs='+', default=[4, 8, 16, 32, 64, 128, 1024])
    p.add_argument('--schedules', nargs='+', choices=list(SCHEDULES), default=list(SCHEDULES))
    p.add_argument('--outdir', default='results')
    p.add_argument('--anchor-steps', type=int, default=1024)
    p.add_argument('--anchor-schedule', choices=list(SCHEDULES), default='quadratic')
    p.add_argument('--anchor-check', action='store_true',
                   help='also compare 512/1024/2048-step solves on the same points')
    p.add_argument('--plots-only', action='store_true', help='redraw figures from results/sweep_dev.csv')
    a = p.parse_args()
    if a.plots_only:
        with open(ROOT / a.outdir / 'sweep_dev.csv') as f:
            rows = [{k: (v if k in ('case', 'schedule', 'finite') else float(v)) for k, v in r.items()}
                    for r in csv.DictReader(f)]
        for r in rows:
            r['steps'], r['seed'] = int(r['steps']), int(r['seed'])
        plot(rows, ROOT / a.outdir / 'sweep_dev.png')
        plot(rows, ROOT / a.outdir / 'sweep_dev_paired.png', ykey='paired_error', sekey='paired_se',
             ylabel=f'generated − {a.anchor_schedule} {a.anchor_steps}-step anchor')
        print(f"wrote {ROOT / a.outdir / 'sweep_dev.png'} and sweep_dev_paired.png")
        return

    cases = [c for c in json.loads((ROOT / 'data/manifest.json').read_text())['cases']
             if c['split'] == 'development']
    out = ROOT / a.outdir
    out.mkdir(exist_ok=True)

    rows = []
    for c in cases:
        print(f"running {c['name']} ...", flush=True)
        rows += run_case(c, a.steps, a.schedules, (a.anchor_schedule, a.anchor_steps))

    csv_path = out / 'sweep_dev.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {csv_path}')

    summarize(rows, sorted(a.steps))
    if a.anchor_check:
        anchor_check(cases, a.schedules, out / 'anchor_check.csv')
    try:
        plot(rows, out / 'sweep_dev.png')
        print(f"wrote {out / 'sweep_dev.png'}")
        plot(rows, out / 'sweep_dev_paired.png', ykey='paired_error', sekey='paired_se',
             ylabel=f'generated − {a.anchor_schedule} {a.anchor_steps}-step anchor')
        print(f"wrote {out / 'sweep_dev_paired.png'}")
    except ImportError:
        print('matplotlib not installed; skipped plot (pip install matplotlib)')


if __name__ == '__main__':
    main()

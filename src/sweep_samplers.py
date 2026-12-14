import argparse, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.starter import ROOT, rare_region, wilson
from src.samplers import euler, heun, rk4, ddim, dpm_solver_2
from src.sweep import load_case, solve_hits, paired_stats, SCHEDULES


# samplers and score evaluations per step
SAMPLERS = {
    # 'Euler': (euler, 1),
    # 'Heun': (heun, 2),
    # 'RK4': (rk4, 4),
    'DDIM': (ddim, 1),
    'DPM-Solver-2': (dpm_solver_2, 2),
}


# comparing samplers on one dataset
def run_case(info, budgets, schedule):
    rows = []

    with load_case(info) as d:
        means, weights = d['means'], d['weights']
        reference, terminal = d['reference'], d['terminal']
        base_variance = float(d['base_variance'])
        terminal_variance = float(d['terminal_variance'])

        ref_hit = rare_region(reference, means)
        ref_p = float(ref_hit.mean())

        # 1024-step quadratic Euler benchmark
        _, anchor_hit = solve_hits(d, 'quadratic', 1024)

        for name, (sampler, calls_per_step) in SAMPLERS.items():
            for budget in budgets:

                # Equal score evaluations across all samplers
                steps = budget // calls_per_step

                u = np.linspace(1, 0, steps + 1)
                grid = terminal_variance * SCHEDULES[schedule](u)

                # Generate samples from the same noisy points
                gen = sampler(terminal, grid, means, weights, base_variance)

                if not np.isfinite(gen).all():
                    raise ValueError(f'Non-finite samples: {info["name"]}, {name}, {budget}')

                hit = rare_region(gen, means)
                p = float(hit.mean())

                # Statistical uncertainty
                n, n_ref = len(hit), len(ref_hit)
                se = np.sqrt(p*(1-p)/n + ref_p*(1-ref_p)/n_ref)
                lo, hi = wilson(int(hit.sum()), n)

                # Record experimental results
                rows.append({
                    'case': info['name'],
                    'rare_weight': info['rare_weight'],
                    'separation': info['separation'],
                    'seed': info['seed'],
                    'sampler': name,
                    'schedule': schedule,
                    'steps': steps,
                    'score_evaluations': steps * calls_per_step,
                    'rare_prob': p,
                    'ref_prob': ref_p,
                    'error': p - ref_p,
                    'se_diff': float(se),
                    'gen_wilson_lo': lo,
                    'gen_wilson_hi': hi,
                    'anchor_prob': float(anchor_hit.mean()),
                    **paired_stats(hit, anchor_hit),
                    'mean_err_l2': float(np.linalg.norm(gen.mean(0) - reference.mean(0))),
                    'cov_err_fro': float(np.linalg.norm(np.cov(gen.T) - np.cov(reference.T))),
                })

    return rows


# plotting rare-region errors
def plot(rows, path, ykey, sekey, ylabel, schedule):
    weights = sorted({r['rare_weight'] for r in rows})
    seps = sorted({r['separation'] for r in rows})

    fig, axes = plt.subplots(len(weights), len(seps),
                             figsize=(11, 8), squeeze=False)

    # colors = ['blue', 'red', 'green', 'purple', 'orange']
    colors = ['purple', 'orange']

    for i, w in enumerate(weights):
        for j, s in enumerate(seps):
            ax = axes[i, j]

            cell = [r for r in rows if r['rare_weight'] == w
                    and r['separation'] == s]

            seeds = sorted({r['seed'] for r in cell})

            for name, color in zip(SAMPLERS, colors):
                for seed in seeds:

                    pts = [r for r in cell if r['sampler'] == name
                           and r['seed'] == seed]

                    pts = sorted(pts, key=lambda r: r['score_evaluations'])

                    x = [r['score_evaluations'] for r in pts]
                    y = [r[ykey] for r in pts]
                    se = np.array([r[sekey] for r in pts])

                    ax.errorbar(x, y, yerr=1.96*se,
                                color=color, marker='o',
                                ms=3, alpha=0.7, capsize=2,
                                label=name if seed == seeds[0] else None)

            ax.axhline(0, color='black', linewidth=0.8)
            ax.set_xscale('log', base=2)
            ax.set_xlabel('Score evaluations')
            ax.set_ylabel(ylabel)
            ax.set_title(f'Weight {w:.0%}, separation {s}')
            ax.legend(fontsize=8)

    fig.suptitle(f'{schedule.capitalize()} schedule (bars: approximate 95% CI)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Run all development cases and save results
def main():
    p = argparse.ArgumentParser()

    p.add_argument('--budgets', type=int, nargs='+',
                   default=[4, 8, 16, 32, 64, 128])

    p.add_argument('--schedule', choices=["uniform", "quadratic", "cubic", "quartic"],
                   default='quadratic')

    a = p.parse_args()

    if any(b < 4 or b % 4 != 0 for b in a.budgets):
        p.error('Score evaluation budgets must be positive multiples of 4.')

    cases = json.loads((ROOT/'data/manifest.json').read_text())['cases']
    cases = [c for c in cases if c['split'] == 'development']

    # out = ROOT/'results'/'sampler_tests'/a.schedule
    out = ROOT/'results'/'ddim_dpm_tests'/a.schedule
    out.mkdir(parents=True, exist_ok=True)

    rows = []

    for c in cases:
        print(f'Running {c["name"]}...', flush=True)
        rows += run_case(c, a.budgets, a.schedule)

    # Save numerical results
    with open(out/'sweep_samplers.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Error against reference points
    plot(rows, out/'sweep_samplers.png',
         'error', 'se_diff', 'Generated - reference', a.schedule)

    # Error against 1024-step Euler benchmark
    plot(rows, out/'sweep_samplers_paired.png',
         'paired_error', 'paired_se',
         'Generated - 1024-step anchor', a.schedule)

    print(f'Results saved in {out}')


if __name__ == '__main__':
    main()
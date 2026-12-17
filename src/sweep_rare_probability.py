import csv, json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

from src.starter import ROOT, rare_region, wilson
from src.samplers import euler, ddim, dpm_solver_2

# the samplers and score evaluations per step
SAMPLERS = {
    'Euler': (euler, 1),
    'DDIM': (ddim, 1),
    'Second-order DPM-Solver': (dpm_solver_2, 2),
}

budget = 16
# schedules = ['uniform', 'quadratic']
schedules = ['uniform']
colors = ['blue', 'purple', 'orange']

# analytical rare-region probability
def exact_probability(v, r, s, b):
    q = norm.cdf(s / np.sqrt(2*(b + v)))
    return (1-r)*q*(1-q) + r*q**2

# getting the development datasets
cases = json.loads((ROOT/'data/manifest.json').read_text())['cases']
cases = [c for c in cases if c['split'] == 'development']

out = ROOT/'results'/'rare_probability_samplers'
out.mkdir(parents=True, exist_ok=True)

configs = [(0.02, 0.8), (0.02, 2.0),
           (0.08, 0.8), (0.08, 2.0)]

rows = []
for schedule in schedules:

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    for ax, (r, s) in zip(axes.flat, configs):

        for (name, (sampler, calls)), color in zip(SAMPLERS.items(), colors):

            steps = budget // calls
            counts = []
            total = 0

            for c in cases:
                if c['rare_weight'] != r or c['separation'] != s:
                    continue

                with np.load(ROOT/'data'/c['split']/f"{c['name']}.npz") as d:

                    x = np.array(d['terminal'], dtype=float, copy=True)
                    means = d['means']
                    weights = d['weights']
                    b = float(d['base_variance'])
                    vmax = float(d['terminal_variance'])

                    u = np.linspace(1, 0, steps + 1)
                    grid = vmax * (u if schedule == 'uniform' else u**2)

                    hits = []
                    # getting probability at each noise level
                    for i, v in enumerate(grid):

                        count = int(rare_region(x, means).sum())
                        p_sampled = count / len(x)
                        p_exact = exact_probability(v, r, s, b)

                        hits.append(count)

                        rows.append({
                            'case': c['name'],
                            'sampler': name,
                            'schedule': schedule,
                            'steps': steps,
                            'score_evaluations': i*calls,
                            'noise_variance': v,
                            'p_sampled': p_sampled,
                            'p_exact': p_exact,
                            'ratio': p_sampled / p_exact
                        })

                        # performing one denoising step
                        if i < steps:
                            step_grid = grid[i:i+2]
                            x = sampler(x, step_grid, means, weights, b)

                    counts.append(hits)
                    total += len(x)

            # combine the three seeds
            hits = np.sum(counts, axis=0)
            p_sampled = hits / total
            p_exact = exact_probability(grid, r, s, b)
            ratio = p_sampled / p_exact

            # obtaining the 95% CI for the sampled probability
            lo, hi = np.array([wilson(h, total) for h in hits]).T

            ax.plot(grid, ratio, color=color,
                    marker='o', label=name)

            ax.fill_between(grid, lo/p_exact, hi/p_exact,
                            color=color, alpha=0.12)

        ax.axhline(1, color='black', linestyle='--')
        ax.set_xlim(vmax, 0)
        ax.set_xlabel('Noise variance')
        ax.set_ylabel(r'$R_{\mathrm{rare}}(v) = P_{\mathrm{sampled}}(v)/P_{\mathrm{exact}}(v)$')
        ax.set_title(f'Weight {r:.0%}, separation {s}')
        ax.legend()

    # fig.suptitle(f'{schedule.capitalize()} schedule')
    fig.tight_layout()
    fig.savefig(out/f'rare_probability_{schedule}.png', dpi=150)
    plt.close(fig)

with open(out/'rare_probability.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
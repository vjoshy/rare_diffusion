import csv, json
import numpy as np
import matplotlib.pyplot as plt

from src.starter import ROOT
from src.samplers import euler, heun, rk4, ddim, dpm_solver_2

# samplers and score evaluations per step
SAMPLERS = {
    'Euler': (euler, 1),
    # 'Heun': (heun, 2),
    # 'RK4': (rk4, 4),
    'DDIM': (ddim, 1),
    'DPM-Solver-2': (dpm_solver_2, 2),
}

budgets = [4, 8, 16, 32, 64, 128]
# schedules = ['uniform', 'quadratic']
schedules = ['custom']
# colors = ['blue', 'red', 'green', 'purple', 'orange']
colors = ['blue', 'purple', 'orange']

# sliced Wasserstein distance using 32 directions
angles = np.linspace(0, np.pi, 32, endpoint=False)
directions = np.array([np.cos(angles), np.sin(angles)])

def sliced_wasserstein(gen, ref_sorted):
    gen_sorted = np.sort(gen @ directions, axis=0)

    assert len(ref_sorted) % len(gen_sorted) == 0
    ratio = len(ref_sorted) // len(gen_sorted)
    gen_sorted = np.repeat(gen_sorted, ratio, axis=0)

    return float(np.sqrt(np.mean((gen_sorted - ref_sorted)**2)))


# running all development cases
cases = json.loads((ROOT/'data/manifest.json').read_text())['cases']
cases = [c for c in cases if c['split'] == 'development']

rows = []

for c in cases:
    print('Running:', c['name'], flush=True)

    d = np.load(ROOT/'data'/c['split']/f"{c['name']}.npz")
    reference = d['reference']
    ref_sorted = np.sort(reference @ directions, axis=0)

    for schedule in schedules:
        for name, (sampler, calls) in SAMPLERS.items():
            for budget in budgets:

                steps = budget // calls
                # u = np.linspace(1, 0, steps + 1)

                # grid = float(d['terminal_variance']) * (
                #     u if schedule == 'uniform' else u**2
                # )
                # Allocate approximately 75% of steps between noise levels 2 and 0
                low_steps = min(steps-1, max(1, int(0.80*steps)))
                high_steps = steps - low_steps

                high_grid = np.linspace(float(d['terminal_variance']), 2, high_steps + 1)
                # low_grid = np.linspace(2, 0, low_steps + 1)

                # apply quadratic spacing within this low grid
                low_grid = 2 * np.linspace(1, 0, low_steps + 1)**2

                grid = np.concatenate([high_grid, low_grid[1:]])

                gen = sampler(
                    d['terminal'], grid, d['means'],
                    d['weights'], float(d['base_variance'])
                )

                distance = sliced_wasserstein(gen, ref_sorted)

                rows.append({
                    'case': c['name'],
                    'rare_weight': c['rare_weight'],
                    'separation': c['separation'],
                    'seed': c['seed'],
                    'sampler': name,
                    'schedule': schedule,
                    'score_evaluations': budget,
                    'wasserstein': distance
                })
# out = ROOT/'results'/'wasserstein_tests'
# out = ROOT/'results'/'wasserstein_euler_ddim_dpm'
out = ROOT/'results'/'wasserstein_custom_schedule'
out.mkdir(parents=True, exist_ok=True)

with open(out/'wasserstein.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

for schedule in schedules:

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    configs = [(0.02, 0.8), (0.02, 2.0),
               (0.08, 0.8), (0.08, 2.0)]

    for ax, (r, s) in zip(axes.flat, configs):
        for name, color in zip(SAMPLERS, colors):

            distances = []

            for budget in budgets:
                values = [
                    row['wasserstein'] for row in rows
                    if row['rare_weight'] == r
                    and row['separation'] == s
                    and row['sampler'] == name
                    and row['schedule'] == schedule
                    and row['score_evaluations'] == budget
                ]

                distances.append(np.mean(values))

            ax.plot(budgets, distances, color=color,
                    marker='o', label=name)

        ax.set_xscale('log', base=2)
        ax.set_xlabel('Score evaluations')
        ax.set_ylabel('Sliced Wasserstein distance')
        ax.set_title(f'Weight {r:.0%}, separation {s}')
        ax.legend()

    fig.suptitle(f'{schedule.capitalize()} schedule')
    fig.tight_layout()
    fig.savefig(out/f'wasserstein_{schedule}.png', dpi=150)
    plt.close(fig)
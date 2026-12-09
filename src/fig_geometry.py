"""Report figure: the three-component mixture and the rare region at both separations.

Draws fresh samples from the same mixture definition as generate_data.py, keeping
the latent component labels, so points from the common components that land in
the rare region are visible. Reads no data files.

Outputs results/fig_geometry.pdf and results/fig_geometry.png.

Usage:
  python -m src.fig_geometry               # rare weight 8%
  python -m src.fig_geometry --weight 0.02
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from src.starter import rare_region

ROOT = Path(__file__).resolve().parent.parent  # project root (scripts live in src/)
SD = 0.35
COMMON, RARE = '#257de0', '#f47230'   # reference palette slots 1 and 2
INK, INK2 = '#191919', '#666666'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weight', type=float, default=0.08)
    p.add_argument('--n', type=int, default=3000)
    p.add_argument('--outdir', default='results')
    a = p.parse_args()

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    lim_x, lim_y = (-3.4, 3.4), (-1.7, 3.6)
    rng = np.random.default_rng(0)

    for ax, s in zip(axes, [0.8, 2.0]):
        means = np.array([[-s, 0.], [s, 0.], [0., s]])
        weights = np.array([(1 - a.weight) / 2, (1 - a.weight) / 2, a.weight])
        comp = rng.choice(3, size=a.n, p=weights)
        x = means[comp] + rng.normal(0, SD, (a.n, 2))
        in_r = rare_region(x, means)

        # Rare region = nearest mean is R. With these means it is the wedge y > |x|
        # for every separation; only the components move.
        top = lim_y[1]
        ax.fill([0, -top, top], [0, top, top], color=RARE, alpha=.10, lw=0, zorder=0)
        ax.plot([-top, 0, top], [top, 0, top], color=RARE, lw=1.2, ls='--', zorder=1)

        # Points: common = blue circles, rare = orange triangles.
        c = comp < 2
        ax.scatter(x[c, 0], x[c, 1], s=5, color=COMMON, alpha=.35, lw=0, zorder=2)
        ax.scatter(x[~c, 0], x[~c, 1], s=14, marker='^', color=RARE, alpha=.8, lw=0, zorder=3)

        # Centers with 2-sd circles.
        t = np.linspace(0, 2 * np.pi, 200)
        for (mx, my), lab, col in zip(means, ['A', 'B', 'R'], [COMMON, COMMON, RARE]):
            ax.plot(mx + 2 * SD * np.cos(t), my + 2 * SD * np.sin(t), color=col, lw=1, zorder=4)
            ax.plot(mx, my, marker='+', color=INK, ms=7, mew=1.2, zorder=5)
            dy = -2 * SD - .3 if lab != 'R' else 2 * SD + .12
            ax.text(mx, my + dy, lab, ha='center', va='bottom', color=INK, fontsize=10,
                    fontweight='bold', zorder=5,
                    path_effects=[pe.withStroke(linewidth=3, foreground='white')])

        # Exact split of the rare-region probability (large Monte Carlo, same seedless rule).
        # big = 400_000
        # pc = rare_region(means[0] + rng.normal(0, SD, (big, 2)), means).mean()
        # pr = rare_region(means[2] + rng.normal(0, SD, (big, 2)), means).mean()
        # tot = weights[0] * 2 * pc + weights[2] * pr
        # share_r = weights[2] * pr / tot
        # ax.set_title(f'separation {s}: R–A distance {s * np.sqrt(2) / SD:.1f} sd\n'
        #              f'P(rare region) = {tot:.3f}, {share_r:.0%} of it from R',
        #              fontsize=9, color=INK, loc='left')

        ax.set_xlim(lim_x); ax.set_ylim(lim_y); ax.set_aspect('equal')
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.tick_params(labelleft=True)   # show y tick labels on both panels

    handles = [
        plt.Line2D([], [], ls='', marker='o', ms=4, color=COMMON, label='common components A, B'),
        plt.Line2D([], [], ls='', marker='^', ms=5, color=RARE, label=f'rare component R (weight {a.weight:.0%})'),
        plt.Line2D([], [], color=RARE, ls='--', lw=1.2, label='rare-region boundary (nearest mean = R)'),
        plt.Line2D([], [], color=INK2, lw=1, label='2 sd circle'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(.5, -.03))
    fig.tight_layout(rect=(0, .12, 1, 1))

    out = ROOT / a.outdir
    out.mkdir(exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(out / f'fig_geometry.{ext}', dpi=200, bbox_inches='tight')
    print(f"wrote {out / 'fig_geometry.pdf'} and .png")


if __name__ == '__main__':
    main()

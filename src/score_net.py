"""E7 -- Train a small noise-conditioned score network per case, from that case's TRAINING points only.

Objective (README): noisy input x0 + sqrt(v) eps, denoising-score target -eps / sqrt(v), v bounded away
from 0. We parameterize through a denoiser D (EDM preconditioning, Karras et al. 2022):
    sigma = sqrt(v),  c_in = 1/sqrt(sigma^2 + sd^2),  c_skip = sd^2/(sigma^2 + sd^2),
    c_out = sigma sd / sqrt(sigma^2 + sd^2),  c_noise = log(sigma)/4,
    D(x, v) = c_skip x + c_out F_theta(c_in x, c_noise),      score(x, v) = (D(x, v) - x) / v.
Since score + eps/sigma = (D - x0)/v, the loss ||D - x0||^2 / c_out^2 is the README's denoising-score
loss ||score - (-eps/sqrt(v))||^2 with weight lambda(v) = v^2 / c_out^2 (EDM weighting); the minimizer
is the same exact score. sd = std of the training points (pooled over coordinates).

Smallest variance: training draws v log-uniformly on [V_MIN, V] = [1e-3, 16]. At inference the network
is evaluated at max(v, V_MIN) ("clamp"). The samplers never need v = 0 except RK4's last stage, which the
clamp covers. Justification, measured below with the exact score: the component variance b = 0.1225 is
~120 x V_MIN, so replacing v < V_MIN by V_MIN changes the exact score by < 1% (relative RMS).

Network: MLP, input (c_in x, 16 Fourier features of c_noise), 4 hidden layers x 128, SiLU, output 2
(~51k parameters). Adam, lr 2e-3 -> 1e-5 cosine, 30,000 steps, batch 1,024, EMA 0.999. 10% of the training
points are held out (fixed split); the EMA checkpoint with the lowest held-out loss (fixed noise draws,
checked every 1,000 steps) is kept. One network per case, seeded by the case seed; the same checkpoint is
used for every sampler comparison (E8, E9).

Evaluation (no training data involved): on 20,000 exact draws from p_v at 25 log-spaced v in [1e-4, 16],
  rel_err   = E||s_hat - s||^2 / E||s||^2                (relative score error)
  eps_err   = E[ v ||s_hat - s||^2 ]                      (error in the training metric's units)
  rel_err_R = rel_err on points in the rare region
  (eps_err is kept in the CSV only; it is not plotted)
plus a converged-sampler check: RK4 (quadratic, 512 steps) from the case's terminal points with the
learned score; P_hat(0) vs exact P(0), and paired vs the same solve with the exact score.

Outputs  results/score_nets/<case>.pt, results/score_net_train.csv, results/score_net_error.csv,
         results/score_net_error.png
Usage    python -m src.score_net [--workers 8] [--steps 30000]       (development cases)
         Final cases only with --final (the recipe must be frozen first).
Loading  from src.score_net import learned_score; fn = learned_score(case_name)
         fn(x, v, means, weights, s2) has the same signature as starter.score (means etc. ignored).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import argparse, csv, json, math, time
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
NETS = OUT / 'score_nets'
V_MIN, V_MAX = 1e-3, 16.
HIDDEN, LAYERS, NFREQ = 128, 4, 8
LR, LR_END, BATCH, EMA = 2e-3, 1e-5, 1024, .999
VAL_FRAC, VAL_EVERY, VAL_DRAWS = .1, 1000, 20


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def build(torch):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('freqs', torch.arange(1, NFREQ + 1, dtype=torch.float32) * math.pi)
            layers, d = [], 2 + 2 * NFREQ
            for _ in range(LAYERS):
                layers += [nn.Linear(d, HIDDEN), nn.SiLU()]
                d = HIDDEN
            layers += [nn.Linear(d, 2)]
            self.mlp = nn.Sequential(*layers)
            self.register_buffer('sd', torch.tensor(1.))

        def denoise(self, x, v):
            sig2 = v.clamp(min=V_MIN)[:, None]
            sd2 = self.sd ** 2
            c_in = 1 / torch.sqrt(sig2 + sd2)
            c_skip = sd2 / (sig2 + sd2)
            c_out = torch.sqrt(sig2) * self.sd / torch.sqrt(sig2 + sd2)
            cn = torch.log(sig2) / 8                            # c_noise = log(sigma)/4, in [-0.86, 0.35]
            emb = torch.cat([torch.sin(cn * self.freqs), torch.cos(cn * self.freqs)], 1)
            return c_skip * x + c_out * self.mlp(torch.cat([c_in * x, emb], 1)), c_out

    return Net()


def loss_fn(net, x0, v, eps):
    xn = x0 + v.sqrt()[:, None] * eps
    D, c_out = net.denoise(xn, v)
    return (((D - x0) / c_out) ** 2).sum(1).mean()


def sample_v(torch, n, gen):
    u = torch.rand(n, generator=gen)
    return torch.exp(math.log(V_MIN) + u * (math.log(V_MAX) - math.log(V_MIN)))


def train_case(job):
    name, split, steps = job
    torch = _torch()
    import copy
    d = np.load(ROOT / 'data' / split / f'{name}.npz')
    seed = int(name.split('seed')[1])
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    X = torch.tensor(d['train'], dtype=torch.float32)
    perm = torch.randperm(len(X), generator=gen)
    n_val = int(VAL_FRAC * len(X))
    Xv, Xt = X[perm[:n_val]], X[perm[n_val:]]
    net = build(torch)
    net.sd.fill_(float(Xt.std()))
    ema = copy.deepcopy(net)
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=LR_END)
    # fixed held-out noise draws
    vg = torch.Generator().manual_seed(seed + 1)
    Xv_rep = Xv.repeat(VAL_DRAWS, 1)
    v_val = sample_v(torch, len(Xv_rep), vg)
    e_val = torch.randn(Xv_rep.shape, generator=vg)
    best, best_state, best_step, curve = float('inf'), None, 0, []
    t0 = time.time()
    for it in range(1, steps + 1):
        idx = torch.randint(len(Xt), (BATCH,), generator=gen)
        v = sample_v(torch, BATCH, gen)
        loss = loss_fn(net, Xt[idx], v, torch.randn(BATCH, 2, generator=gen))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(EMA).add_(pn, alpha=1 - EMA)
        if it % VAL_EVERY == 0:
            with torch.no_grad():
                vl = float(loss_fn(ema, Xv_rep, v_val, e_val))
            curve.append((it, loss.item(), vl))
            if vl < best:
                best, best_state, best_step = vl, copy.deepcopy(ema.state_dict()), it
    NETS.mkdir(parents=True, exist_ok=True)
    cfg = {'case': name, 'split': split, 'steps': steps, 'best_step': best_step, 'best_val_loss': best,
           'sd': float(net.sd), 'V_MIN': V_MIN, 'hidden': HIDDEN, 'layers': LAYERS, 'nfreq': NFREQ,
           'n_train': len(Xt), 'n_val': n_val, 'n_params': sum(p.numel() for p in net.parameters()),
           'train_seconds': time.time() - t0, 'curve': curve}
    torch.save({'state_dict': best_state, 'config': cfg}, NETS / f'{name}.pt')
    print(f'{name}: best held-out loss {best:.4f} at step {best_step}  ({cfg["train_seconds"]:.0f}s)', flush=True)
    return cfg


# ---------------------------------------------------------------- loading
_CACHE = {}


def learned_score(name):
    """Numpy score function with starter.score's signature, backed by the saved checkpoint."""
    if name not in _CACHE:
        torch = _torch()
        ck = torch.load(NETS / f'{name}.pt', weights_only=False)
        net = build(torch)
        net.load_state_dict(ck['state_dict'])
        net.eval()
        _CACHE[name] = (torch, net)
    torch, net = _CACHE[name]

    def fn(x, v, means=None, weights=None, s2=None):
        with torch.no_grad():
            xt = torch.as_tensor(np.asarray(x), dtype=torch.float32)
            vv = max(float(v), V_MIN)
            vt = torch.full((len(xt),), vv, dtype=torch.float32)
            D, _ = net.denoise(xt, vt)
            return ((D - xt) / vv).double().numpy()
    return fn


# ---------------------------------------------------------------- evaluation
def evaluate_case(name_split):
    name, split = name_split
    from src.starter import score, rare_region
    from src.samplers import rk4_sample
    from src.prob_alloc import P
    d = np.load(ROOT / 'data' / split / f'{name}.npz')
    means, weights, b = d['means'], d['weights'], float(d['base_variance'])
    r, s = float(weights[2]), float(means[1, 0])
    fn = learned_score(name)
    rng = np.random.default_rng(np.random.SeedSequence([int(name.split('seed')[1]), 77]))
    rows = []
    for v in np.geomspace(1e-4, V_MAX, 25):
        comp = rng.choice(3, size=20_000, p=weights)
        x = means[comp] + rng.normal(0, np.sqrt(b + v), (20_000, 2))
        se, sh = score(x, v, means, weights, b), fn(x, v)
        err = np.sum((sh - se) ** 2, 1)
        nrm = np.sum(se ** 2, 1)
        R = rare_region(x, means)
        clamp = (np.sum((score(x, V_MIN, means, weights, b) - se) ** 2) / nrm.sum()) if v < V_MIN else 0.
        rows.append({'case': name, 'rare_weight': r, 'separation': s, 'v': float(v),
                     'rel_err': float(err.sum() / nrm.sum()), 'eps_err': float(v * err.mean()),
                     'rel_err_R': float(err[R].sum() / nrm[R].sum()), 'exact_clamp_rel_err': float(clamp)})
    # converged-sampler check: learned vs exact score, same terminal points and grid
    V = float(d['terminal_variance'])
    T0 = d['terminal'].astype(float)
    g = V * np.linspace(1, 0, 513) ** 2
    import src.samplers as S
    xe = rk4_sample(T0, g, means, weights, b)
    orig = S.score
    try:
        S.score = lambda y, w, *a: fn(y, w)
        xl = rk4_sample(T0, g, means, weights, b)
    finally:
        S.score = orig
    he, hl = rare_region(xe, means), rare_region(xl, means)
    P0 = float(P(0., r, s, b))
    dif = hl.astype(float) - he
    conv = {'case': name, 'rare_weight': r, 'separation': s, 'P0_exact': P0,
            'P_hat_exact_score': float(he.mean()), 'P_hat_learned_score': float(hl.mean()),
            'learned_minus_exact_paired': float(dif.mean()), 'paired_se': float(dif.std(ddof=1) / np.sqrt(len(dif))),
            'flips_in': int(np.sum(hl & ~he)), 'flips_out': int(np.sum(~hl & he)),
            'finite': bool(np.isfinite(xl).all())}
    return rows, conv


def plots(err):
    """Two panels: relative score error over the whole distribution and in the rare region, vs noise variance.
    One line per development cell (mean of 3 seeds), shaded band = range over seeds."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK2, GRID = '#666666', '#e6e6e6'
    cols = {(0.02, 0.8): '#257de0', (0.08, 0.8): '#f47230', (0.02, 2.0): '#00b894', (0.08, 2.0): '#f2a600'}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, key, yl in [(axes[0], 'rel_err', 'relative score error  E‖ŝ − s‖² / E‖s‖²'),
                        (axes[1], 'rel_err_R', None)]:
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
        ax.axvline(V_MIN, color=INK2, lw=1, ls='--')
        for (r, s), col in cols.items():
            g = err[(err.rare_weight == r) & (err.separation == s)].groupby('v')[key]
            ax.fill_between(g.min().index, g.min(), g.max(), color=col, alpha=.18, lw=0)
            ax.plot(g.mean().index, g.mean(), color=col, lw=2, label=f'r = {r:g}, s = {s:g}')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('noise variance v', fontsize=8, color=INK2)
        if yl:
            ax.set_ylabel(yl, fontsize=8, color=INK2)
    axes[0].set_title('whole distribution', fontsize=9, loc='left')
    axes[1].set_title('rare region only', fontsize=9, loc='left')
    h, l = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=1, ls='--')); l.append('v_min = 10⁻³ (clamped below)')
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, 1.07))
    fig.tight_layout()
    fig.savefig(OUT / 'score_net_error.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    print(f"wrote {OUT / 'score_net_error.png'}")


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); w.writerows(rows)
    print(f'wrote {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--steps', type=int, default=30_000)
    ap.add_argument('--final', action='store_true', help='train on data/final (only after the recipe is frozen)')
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--plots-only', action='store_true')
    ap.add_argument('--cases', nargs='*', help='subset of case names (for smoke tests)')
    a = ap.parse_args()
    split = 'final' if a.final else 'development'
    man = json.loads((ROOT / 'data/manifest.json').read_text())['cases']
    names = [c['name'] for c in man if c['split'] == split]
    if a.cases:
        names = [n for n in names if n in a.cases]
    tag = '' if not a.final else '_final'
    if a.plots_only:
        import pandas as pd
        plots(pd.read_csv(OUT / 'score_net_error.csv'))
        return
    if not a.eval_only:
        with Pool(a.workers) as pool:
            cfgs = list(pool.imap_unordered(train_case, [(n, split, a.steps) for n in names]))
        write_csv([{k: v for k, v in c.items() if k != 'curve'} for c in cfgs], OUT / f'score_net_train{tag}.csv')
    with Pool(a.workers) as pool:
        res = list(pool.imap_unordered(evaluate_case, [(n, split) for n in names]))
    err = [r for rows, _ in res for r in rows]
    conv = [c for _, c in res]
    write_csv(err, OUT / f'score_net_error{tag}.csv')
    write_csv(conv, OUT / f'score_net_converged{tag}.csv')
    import pandas as pd
    e = pd.DataFrame(err)
    print('\nRelative score error by v (mean over cases in each cell)')
    piv = e[e.v.isin(sorted(e.v.unique())[::3])].pivot_table(index=['rare_weight', 'separation'], columns='v', values='rel_err')
    piv.columns = [f'{c:.0e}' for c in piv.columns]
    print(piv.round(4).to_string())
    print('\nRare-region relative error (same v columns)')
    piv = e[e.v.isin(sorted(e.v.unique())[::3])].pivot_table(index=['rare_weight', 'separation'], columns='v', values='rel_err_R')
    piv.columns = [f'{c:.0e}' for c in piv.columns]
    print(piv.round(4).to_string())
    print(f"\nClamp check (exact score, v < V_MIN replaced by V_MIN): max relative error "
          f"{e.exact_clamp_rel_err.max():.2e}")
    print('\nConverged sampler (RK4 quadratic 512): learned score vs exact score, same terminal points')
    print(pd.DataFrame(conv).sort_values('case').round(5).to_string(index=False))
    if not a.final:
        plots(e)


if __name__ == '__main__':
    main()

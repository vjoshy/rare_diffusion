"""Probability-based step allocation (probability_based_allocation.tex, Sections 1-5).

Geometry: means (-s,0), (s,0), (0,s); weights ((1-r)/2, (1-r)/2, r); base variance b; rare region
R = {x2 > |x1|}. With z(v) = s / sqrt(2(b+v)) and q = Phi(z),
    P(v)  = (1-r) q (1-q) + r q^2                        exact Pr_{p_v}(X in R)       (eq. p)
    P'(v) = [(1-r) + 2(2r-1) q] q'(v),  q' = phi(z) z',  z' = -s / (2 sqrt2 (b+v)^{3/2})
Monitor g = |P'|. Cumulative variation L(v) is closed form (turning point v* where
q = (1-r)/(2(1-2r)), only if 0 < v* < V). Grids:
    H_P = L(v)/L(V),  H_log = log1p(v/b)/log1p(V/b),  H_alpha = (1-alpha) H_P + alpha H_log,
    ascending u_i = H_alpha^{-1}(i/N) by Brent; returned DESCENDING for the samplers.
No score evaluations, pilots or random numbers.

Study settings: absolute rule (alpha = 0, schedule 'prob') and safeguard (alpha = 0.5, schedule
'prob_a0.5'). log_grid (alpha = 1, schedule 'logvar') is the log-total-variance baseline.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

B_BASE = .35 ** 2


def q_and_1mq(v, s, b):
    z = s / np.sqrt(2 * (b + v))
    return norm.cdf(z), norm.sf(z)                       # survival function for 1 - q (stable when q ~ 1)


def P(v, r, s, b=B_BASE):
    q, qc = q_and_1mq(v, s, b)
    return (1 - r) * q * qc + r * q ** 2


def dP(v, r, s, b=B_BASE):
    z = s / np.sqrt(2 * (b + v))
    zp = -s / (2 * np.sqrt(2) * (b + v) ** 1.5)
    q = norm.cdf(z)
    return ((1 - r) + 2 * (2 * r - 1) * q) * norm.pdf(z) * zp


def turning_point(r, s, b, V):
    """Interior stationary point of P in (0, V), or None."""
    if not r < 1 / 3:
        return None
    qs = (1 - r) / (2 * (1 - 2 * r))
    if not .5 < qs < 1:
        return None
    vs = s ** 2 / (2 * norm.ppf(qs) ** 2) - b
    return vs if 0 < vs < V else None


def cum_variation(v, r, s, b, V):
    """L(v) = int_0^v |P'|, closed form via the (at most one) turning point."""
    v = np.asarray(v, float)
    P0 = P(0., r, s, b)
    vs = turning_point(r, s, b, V)
    if vs is None:
        return np.abs(P(v, r, s, b) - P0)
    Ps = P(vs, r, s, b)
    return np.where(v <= vs, np.abs(P(v, r, s, b) - P0), abs(Ps - P0) + np.abs(P(v, r, s, b) - Ps))


def H_log(v, b, V):
    return np.log1p(np.asarray(v, float) / b) / np.log1p(V / b)


def log_B(V, s2):
    return float(np.log1p(V / s2))


def log_grid(N, V, s2):
    """Equal relative steps: nodes uniform in log(sigma0^2 + v). Descending V ... 0."""
    B = log_B(V, s2)
    g = (s2 + V) * np.exp(-np.arange(N + 1) * B / N) - s2
    g[0], g[-1] = V, 0.
    return g


def make_H(r, s, b, V, alpha):
    LV = float(cum_variation(V, r, s, b, V))
    if LV <= 1e-15:
        return (lambda v: H_log(v, b, V)), True
    return (lambda v: (1 - alpha) * cum_variation(v, r, s, b, V) / LV + alpha * H_log(v, b, V)), False


def make_grid(r, s, N, alpha, b=B_BASE, V=16.):
    """Descending variance grid V = v_0 > ... > v_N = 0 (sampler order)."""
    H, fallback = make_H(r, s, b, V, alpha)
    u = np.empty(N + 1)
    u[0], u[-1] = 0., V
    for i in range(1, N):
        u[i] = brentq(lambda v: float(H(v)) - i / N, 0., V, xtol=1e-14, rtol=1e-14, maxiter=500)
    return u[::-1].copy()


def check_grid(grid, r, s, N, alpha, b=B_BASE, V=16., tol=1e-9):
    """Section 4 step 5: finite, strictly ordered, exact endpoints, |H(u_i) - i/N| < tol, step bound,
    equal variation for alpha = 0."""
    u = grid[::-1]
    H, fallback = make_H(r, s, b, V, alpha)
    out = {'finite': bool(np.all(np.isfinite(u))), 'ordered': bool(np.all(np.diff(u) > 0)),
           'endpoints': bool(u[0] == 0. and u[-1] == V),
           'max_H_err': float(np.max(np.abs(H(u) - np.arange(N + 1) / N))), 'fallback_log': fallback}
    rel = np.diff(u) / (b + u[1:])                               # (u_{i+1}-u_i)/(b+u_{i+1})
    out['max_rel_step'] = float(rel.max())
    if alpha > 0:
        out['rel_step_bound'] = float(1 - np.exp(-np.log1p(V / b) / (alpha * N)))
        out['bound_ok'] = bool(rel.max() <= out['rel_step_bound'] + tol)
    if alpha == 0 and not fallback:
        Lc = cum_variation(u, r, s, b, V)
        inc = np.diff(Lc)
        out['equal_variation_rel_spread'] = float((inc.max() - inc.min()) / inc.mean())
    out['ok'] = out['finite'] and out['ordered'] and out['endpoints'] and out['max_H_err'] < tol and out.get('bound_ok', True)
    return out


def self_test():
    """Section 4 steps 2-3 checks, including a synthetic case with an interior turning point."""
    rows = []
    b, V = B_BASE, 16.
    rng = np.random.default_rng(0)
    for r, s in [(.02, .8), (.02, 2.), (.08, .8), (.08, 2.), (.3, 2.)]:        # last: turning point inside
        vs = turning_point(r, s, b, V)
        # Monte Carlo check of P(v) at a few v
        mc = []
        for v in [0., 1., 16.]:
            n = 2_000_000
            comp = rng.choice(3, size=n, p=[(1 - r) / 2, (1 - r) / 2, r])
            means = np.array([[-s, 0], [s, 0], [0, s]])
            x = means[comp] + rng.normal(0, np.sqrt(b + v), (n, 2))
            p = np.mean(x[:, 1] > np.abs(x[:, 0]))
            mc.append(abs(p - P(v, r, s, b)) / np.sqrt(p * (1 - p) / n))
        vv = np.concatenate([np.geomspace(1e-3, V - 1e-3, 50)])
        h = 1e-6 * (b + vv)
        fd = (P(vv + h, r, s, b) - P(vv - h, r, s, b)) / (2 * h)
        fd_err = float(np.max(np.abs(fd - dP(vv, r, s, b)) / np.max(np.abs(dP(vv, r, s, b)))))
        # dense log(b+v) quadrature of |P'| (turning point inserted) vs closed-form cumulative variation
        grid = b * np.expm1(np.linspace(0, np.log1p(V / b), 400_001))
        if vs is not None:
            grid = np.sort(np.append(grid, vs))
        g = np.abs(dP(grid, r, s, b))
        cum = np.concatenate([[0], np.cumsum(.5 * (g[1:] + g[:-1]) * np.diff(grid))])
        quad_err = float(np.max(np.abs(cum - cum_variation(grid, r, s, b, V))) / cum[-1])
        net, tot = abs(P(V, r, s, b) - P(0, r, s, b)), float(cum_variation(V, r, s, b, V))
        rows.append({'r': r, 's': s, 'turning_point': vs, 'P0': P(0., r, s, b), 'max_MC_z': max(mc),
                     'dP_fd_rel_err': fd_err, 'cumvar_vs_quadrature_rel_err': quad_err,
                     'net_change': net, 'total_variation': tot})
    return rows

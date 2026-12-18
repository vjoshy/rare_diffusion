"""Deterministic PF-ODE samplers on a given variance grid V = v_0 > ... > v_N = 0.

All use the exact mixture score s(x, v) (starter.score). Noise level sigma = sqrt(v); the
denoiser (Tweedie / x0-prediction) is D(x, v) = x + v s(x, v); the eps-prediction is
eps(x, v) = -sqrt(v) s(x, v).

  euler   dx/dv = -s/2, explicit Euler in v                        1 score eval / step
  ddim    deterministic DDIM (VE form): x' = (sigma'/sigma) x + (1 - sigma'/sigma) D(x, v)
          = Euler in sigma on dx/dsigma = eps; last step returns D    1 eval / step
  dpm     DPM-Solver++(2M) (Lu et al. 2022), multistep, data prediction, lambda = -log sigma;
          first step and the step to sigma = 0 are first order (k-diffusion convention)
                                                                    1 eval / step

rk4_sample (classical RK4, 4 evals / step) is the high-accuracy reference solver used for the
paired anchor; it is not one of the compared samplers.
"""
import numpy as np
from src.starter import score


def nfe(name, N):
    return N


def euler(x, grid, means, weights, s2, traj=None):
    x = np.array(x, float, copy=True)
    for v, vn in zip(grid[:-1], grid[1:]):
        x = x + (vn - v) * (-.5 * score(x, v, means, weights, s2))
        if traj is not None:
            traj.append(x)
    return x


def _denoise(x, v, means, weights, s2):
    return x + v * score(x, v, means, weights, s2)


def ddim(x, grid, means, weights, s2, traj=None):
    x = np.array(x, float, copy=True)
    for v, vn in zip(grid[:-1], grid[1:]):
        ratio = np.sqrt(vn / v)
        x = ratio * x + (1 - ratio) * _denoise(x, v, means, weights, s2)
        if traj is not None:
            traj.append(x)
    return x


def dpm(x, grid, means, weights, s2, traj=None):
    """DPM-Solver++(2M) for the VE process (alpha = 1, sigma = sqrt(v))."""
    x = np.array(x, float, copy=True)
    sig = np.sqrt(grid)
    old = None
    for i in range(len(grid) - 1):
        D = _denoise(x, grid[i], means, weights, s2)
        ratio = sig[i + 1] / sig[i]                       # = exp(-h), h = lambda_{i+1} - lambda_i
        if old is None or sig[i + 1] == 0:
            Dm = D
        else:
            h = np.log(sig[i] / sig[i + 1])
            h_last = np.log(sig[i - 1] / sig[i])
            r = h_last / h
            Dm = (1 + 1 / (2 * r)) * D - (1 / (2 * r)) * old
        x = ratio * x + (1 - ratio) * Dm
        old = D
        if traj is not None:
            traj.append(x)
    return x


def _rk4_step(x, v, h, means, weights, base_variance):
    f = lambda y, w: -.5 * score(y, w, means, weights, base_variance)
    k1 = f(x, v)
    k2 = f(x + .5 * h * k1, v + .5 * h)
    k3 = f(x + .5 * h * k2, v + .5 * h)
    k4 = f(x + h * k3, v + h)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_sample(terminal, grid, means, weights, base_variance):
    """Reference solver: one classical RK4 step per grid interval."""
    x = np.array(terminal, dtype=float, copy=True)
    for v, next_v in zip(grid[:-1], grid[1:]):
        x = _rk4_step(x, v, next_v - v, means, weights, base_variance)
    return x


SAMPLERS = {'euler': euler, 'ddim': ddim, 'dpm': dpm}

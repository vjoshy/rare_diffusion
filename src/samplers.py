import numpy as np
from src.starter import sample, score


# Euler sampler (1 score evaluation per step)
def euler(terminal, grid, means, weights, base_variance):
    return sample(terminal, grid, means, weights, base_variance)


# Heun sampler (2 score evaluations per step)
def heun(terminal, grid, means, weights, base_variance):
    x = np.array(terminal, dtype=float, copy=True)

    for v, next_v in zip(grid[:-1], grid[1:]):
        h = next_v - v

        k1 = -0.5 * score(x, v, means, weights, base_variance)
        k2 = -0.5 * score(x + h*k1, next_v, means, weights, base_variance)

        x += h * (k1 + k2) / 2

    return x


# Fourth-order Runge-Kutta sampler (4 score evaluations per step)
def rk4(terminal, grid, means, weights, base_variance):
    x = np.array(terminal, dtype=float, copy=True)

    for v, next_v in zip(grid[:-1], grid[1:]):
        h = next_v - v
        mid_v = v + h/2

        k1 = -0.5 * score(x, v, means, weights, base_variance)
        k2 = -0.5 * score(x + h*k1/2, mid_v, means, weights, base_variance)
        k3 = -0.5 * score(x + h*k2/2, mid_v, means, weights, base_variance)
        k4 = -0.5 * score(x + h*k3, next_v, means, weights, base_variance)

        x += h * (k1 + 2*k2 + 2*k3 + k4) / 6

    return x


# Deterministic DDIM sampler (1 score evaluation per step)
def ddim(terminal, grid, means, weights, base_variance):
    x = np.array(terminal, dtype=float, copy=True)

    for v, next_v in zip(grid[:-1], grid[1:]):
        sigma = np.sqrt(v)
        next_sigma = np.sqrt(next_v)

        eps = -sigma * score(x, v, means, weights, base_variance)

        x += (next_sigma - sigma) * eps

    return x


# DPM-Solver-2 with zero-noise midpoint step (2 score evaluations per step)
def dpm_solver_2(terminal, grid, means, weights, base_variance):
    x = np.array(terminal, dtype=float, copy=True)

    for v, next_v in zip(grid[:-1], grid[1:]):
        sigma = np.sqrt(v)
        next_sigma = np.sqrt(next_v)

        if next_sigma == 0:
            mid_sigma = sigma / 2
        else:
            mid_sigma = np.sqrt(sigma * next_sigma)

        mid_v = mid_sigma**2

        eps1 = -sigma * score(x, v, means, weights, base_variance)

        x_mid = x + (mid_sigma - sigma) * eps1

        eps2 = -mid_sigma * score(x_mid, mid_v, means, weights, base_variance)

        x += (next_sigma - sigma) * eps2

    return x
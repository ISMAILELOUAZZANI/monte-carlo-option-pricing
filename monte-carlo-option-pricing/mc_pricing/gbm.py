"""Geometric Brownian Motion path simulation under the risk-neutral measure."""

from __future__ import annotations

import numpy as np


def paths_from_normals(
    s0: float, r: float, sigma: float, dt: float, z: np.ndarray
) -> np.ndarray:
    """Build GBM paths from a given matrix of standard normal draws.

    Uses the exact solution of the GBM SDE over each step:

        S_{t+dt} = S_t * exp((r - sigma^2 / 2) dt + sigma sqrt(dt) Z)

    Parameters
    ----------
    s0 : initial spot price
    r : risk-free rate (annualised, continuous compounding)
    sigma : volatility (annualised)
    dt : time-step length in years
    z : array of shape (n_paths, n_steps) of N(0, 1) draws

    Returns
    -------
    np.ndarray of shape (n_paths, n_steps + 1), first column equal to ``s0``.
    """
    n_paths, n_steps = z.shape
    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * z
    log_returns = np.cumsum(drift + diffusion, axis=1)

    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.exp(log_returns)
    return paths


def simulate_gbm_paths(
    s0: float,
    r: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    antithetic: bool = False,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate risk-neutral GBM stock price paths.

    Because the log-Euler scheme is *exact* for GBM, the distribution of the
    simulated terminal price is correct for any number of steps (a single
    step already suffices for European payoffs; more steps are needed for
    path-dependent payoffs such as Asian or barrier options).

    Parameters
    ----------
    s0 : initial spot price
    r : risk-free rate (annualised, continuous compounding)
    sigma : volatility (annualised)
    maturity : time horizon in years
    n_steps : number of time steps per path
    n_paths : number of simulated paths
    antithetic : if True, half the paths use negated Gaussian draws
    seed : optional seed for reproducibility

    Returns
    -------
    np.ndarray of shape (n_paths, n_steps + 1), including the initial price.
    """
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be >= 1")

    rng = np.random.default_rng(seed)
    dt = maturity / n_steps

    if antithetic:
        half = (n_paths + 1) // 2
        z_half = rng.standard_normal((half, n_steps))
        z = np.concatenate([z_half, -z_half], axis=0)[:n_paths]
    else:
        z = rng.standard_normal((n_paths, n_steps))

    return paths_from_normals(s0, r, sigma, dt, z)

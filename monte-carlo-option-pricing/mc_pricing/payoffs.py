"""Payoff functions.

Every payoff operates on a path array of shape ``(n_paths, n_steps + 1)`` as
produced by :func:`mc_pricing.gbm.simulate_gbm_paths` and returns one payoff
per path.
"""

from __future__ import annotations

import numpy as np


def european_call(paths: np.ndarray, strike: float) -> np.ndarray:
    """max(S_T - K, 0) -- depends only on the terminal price."""
    return np.maximum(paths[:, -1] - strike, 0.0)


def european_put(paths: np.ndarray, strike: float) -> np.ndarray:
    """max(K - S_T, 0) -- depends only on the terminal price."""
    return np.maximum(strike - paths[:, -1], 0.0)


def asian_arithmetic_call(paths: np.ndarray, strike: float) -> np.ndarray:
    """Arithmetic-average Asian call: max(mean(S) - K, 0).

    The average is taken over the monitoring dates (all steps after t=0).
    No closed-form price exists for the arithmetic average, which makes this
    payoff a natural use case for Monte Carlo.
    """
    average = paths[:, 1:].mean(axis=1)
    return np.maximum(average - strike, 0.0)


def up_and_out_call(paths: np.ndarray, strike: float, barrier: float) -> np.ndarray:
    """Up-and-out barrier call with discrete (per-step) monitoring.

    The option is knocked out -- pays zero -- as soon as the path touches or
    exceeds the barrier level at any monitoring date.
    """
    if barrier <= strike:
        raise ValueError("barrier must be above the strike for an up-and-out call")
    alive = paths.max(axis=1) < barrier
    return np.where(alive, np.maximum(paths[:, -1] - strike, 0.0), 0.0)

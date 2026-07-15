"""Monte Carlo pricing engine.

Risk-neutral valuation: the option price is the discounted expected payoff
under the risk-neutral measure,

    V = exp(-r T) * E_Q[ payoff ],

estimated by the sample mean over N simulated paths. Every estimate ships
with its standard error and a 95% confidence interval, and two classical
variance-reduction techniques are provided: antithetic variates and a
control variate based on the terminal stock price.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .gbm import paths_from_normals, simulate_gbm_paths

Z_95 = 1.959963984540054  # 97.5% quantile of the standard normal

PayoffFn = Callable[..., np.ndarray]


@dataclass(frozen=True)
class MCResult:
    """A Monte Carlo price with its uncertainty."""

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int

    def __str__(self) -> str:
        return (
            f"{self.price:.4f} +/- {Z_95 * self.std_error:.4f} "
            f"(95% CI [{self.ci_low:.4f}, {self.ci_high:.4f}], N={self.n_paths:,})"
        )


def discount(payoffs: np.ndarray, r: float, maturity: float) -> np.ndarray:
    """Discount payoffs back to today at the risk-free rate."""
    return np.exp(-r * maturity) * payoffs


def mc_estimate(discounted_payoffs: np.ndarray) -> MCResult:
    """Sample mean, standard error and 95% CI of discounted payoffs."""
    n = len(discounted_payoffs)
    price = float(np.mean(discounted_payoffs))
    se = float(np.std(discounted_payoffs, ddof=1) / np.sqrt(n))
    return MCResult(price, se, price - Z_95 * se, price + Z_95 * se, n)


def price_option(
    payoff_fn: PayoffFn,
    s0: float,
    r: float,
    sigma: float,
    maturity: float,
    n_steps: int = 252,
    n_paths: int = 10_000,
    antithetic: bool = False,
    seed: int | None = None,
    **payoff_kwargs,
) -> MCResult:
    """Plain Monte Carlo price of an arbitrary payoff under GBM."""
    paths = simulate_gbm_paths(
        s0, r, sigma, maturity, n_steps, n_paths, antithetic=antithetic, seed=seed
    )
    payoffs = payoff_fn(paths, **payoff_kwargs)
    return mc_estimate(discount(payoffs, r, maturity))


def price_antithetic(
    payoff_fn: PayoffFn,
    s0: float,
    r: float,
    sigma: float,
    maturity: float,
    n_steps: int = 252,
    n_paths: int = 10_000,
    seed: int | None = None,
    **payoff_kwargs,
) -> MCResult:
    """Antithetic-variates estimator.

    Each Gaussian driver Z is paired with -Z and the two payoffs are averaged
    within the pair. For payoffs monotone in the driver (e.g. vanilla calls),
    the pair members are negatively correlated, which lowers the variance of
    the estimator at the same simulation budget of ``n_paths`` paths.

    The standard error is computed over the *pair means*, which correctly
    accounts for the within-pair dependence (``n_paths`` is rounded down to
    an even number).
    """
    half = n_paths // 2
    if half < 1:
        raise ValueError("n_paths must be >= 2 for antithetic variates")

    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = rng.standard_normal((half, n_steps))

    pay_plus = payoff_fn(paths_from_normals(s0, r, sigma, dt, z), **payoff_kwargs)
    pay_minus = payoff_fn(paths_from_normals(s0, r, sigma, dt, -z), **payoff_kwargs)
    pair_means = 0.5 * (pay_plus + pay_minus)
    return mc_estimate(discount(pair_means, r, maturity))


def price_with_control_variate(
    payoff_fn: PayoffFn,
    s0: float,
    r: float,
    sigma: float,
    maturity: float,
    n_steps: int = 252,
    n_paths: int = 10_000,
    seed: int | None = None,
    **payoff_kwargs,
) -> MCResult:
    """Control-variate estimator using the discounted terminal stock price.

    Under the risk-neutral measure the discounted stock price is a
    martingale, so E[exp(-rT) S_T] = S_0 is known exactly. The adjusted
    estimator

        Y_cv = Y - beta * (exp(-rT) S_T - S_0),
        beta = Cov(Y, C) / Var(C),

    is unbiased and has variance Var(Y) (1 - rho^2), where rho is the
    correlation between the payoff and the control -- a large reduction for
    payoffs highly correlated with S_T (e.g. vanilla calls).
    """
    paths = simulate_gbm_paths(s0, r, sigma, maturity, n_steps, n_paths, seed=seed)
    y = discount(payoff_fn(paths, **payoff_kwargs), r, maturity)
    control = discount(paths[:, -1], r, maturity)  # E[control] = s0 under Q

    cov = np.cov(y, control, ddof=1)
    beta = cov[0, 1] / cov[1, 1]
    y_cv = y - beta * (control - s0)
    return mc_estimate(y_cv)

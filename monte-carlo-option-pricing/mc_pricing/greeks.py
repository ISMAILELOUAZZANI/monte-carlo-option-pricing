"""Monte Carlo Greeks by central finite differences with common random numbers.

Reusing the same random seed for the bumped and base estimates (common random
numbers, CRN) makes the estimated price a smooth function of the bumped
parameter: the simulation noise cancels in the difference, reducing the
variance of the finite-difference estimator by orders of magnitude compared
with independent runs.
"""

from __future__ import annotations

from .pricing import PayoffFn, price_option


def mc_greeks(
    payoff_fn: PayoffFn,
    s0: float,
    r: float,
    sigma: float,
    maturity: float,
    n_steps: int = 252,
    n_paths: int = 100_000,
    seed: int = 0,
    rel_bump_s: float = 0.01,
    bump_sigma: float = 0.01,
    **payoff_kwargs,
) -> dict[str, float]:
    """Estimate delta, gamma and vega of an arbitrary payoff.

    delta = (V(S0+h) - V(S0-h)) / 2h
    gamma = (V(S0+h) - 2 V(S0) + V(S0-h)) / h^2
    vega  = (V(sigma+e) - V(sigma-e)) / 2e

    with all prices computed on the *same* random numbers (same ``seed``).
    """

    def price(s0_: float, sigma_: float) -> float:
        return price_option(
            payoff_fn,
            s0_,
            r,
            sigma_,
            maturity,
            n_steps=n_steps,
            n_paths=n_paths,
            seed=seed,
            **payoff_kwargs,
        ).price

    h = rel_bump_s * s0
    p_up, p_mid, p_down = price(s0 + h, sigma), price(s0, sigma), price(s0 - h, sigma)

    return {
        "price": p_mid,
        "delta": (p_up - p_down) / (2.0 * h),
        "gamma": (p_up - 2.0 * p_mid + p_down) / h**2,
        "vega": (price(s0, sigma + bump_sigma) - price(s0, sigma - bump_sigma))
        / (2.0 * bump_sigma),
    }

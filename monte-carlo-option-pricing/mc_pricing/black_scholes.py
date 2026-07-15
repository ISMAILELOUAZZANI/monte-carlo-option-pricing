"""Closed-form Black-Scholes-Merton prices and Greeks for European options.

Used as the analytical benchmark against which the Monte Carlo estimator is
validated (Black & Scholes, 1973).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(
    s0: float, strike: float, r: float, sigma: float, maturity: float
) -> tuple[float, float]:
    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(s0 / strike) + (r + 0.5 * sigma**2) * maturity) / (sigma * sqrt_t)
    return d1, d1 - sigma * sqrt_t


def bs_price(
    s0: float,
    strike: float,
    r: float,
    sigma: float,
    maturity: float,
    option_type: str = "call",
) -> float:
    """European call/put price under the Black-Scholes model."""
    d1, d2 = _d1_d2(s0, strike, r, sigma, maturity)
    disc_k = strike * np.exp(-r * maturity)
    if option_type == "call":
        return float(s0 * norm.cdf(d1) - disc_k * norm.cdf(d2))
    if option_type == "put":
        return float(disc_k * norm.cdf(-d2) - s0 * norm.cdf(-d1))
    raise ValueError("option_type must be 'call' or 'put'")


def bs_greeks(
    s0: float,
    strike: float,
    r: float,
    sigma: float,
    maturity: float,
    option_type: str = "call",
) -> dict[str, float]:
    """Analytical Greeks (delta, gamma, vega, theta, rho)."""
    d1, d2 = _d1_d2(s0, strike, r, sigma, maturity)
    sqrt_t = np.sqrt(maturity)
    pdf_d1 = norm.pdf(d1)
    disc = np.exp(-r * maturity)

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = -s0 * pdf_d1 * sigma / (2 * sqrt_t) - r * strike * disc * norm.cdf(d2)
        rho = strike * maturity * disc * norm.cdf(d2)
    elif option_type == "put":
        delta = norm.cdf(d1) - 1.0
        theta = -s0 * pdf_d1 * sigma / (2 * sqrt_t) + r * strike * disc * norm.cdf(-d2)
        rho = -strike * maturity * disc * norm.cdf(-d2)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return {
        "delta": float(delta),
        "gamma": float(pdf_d1 / (s0 * sigma * sqrt_t)),
        "vega": float(s0 * pdf_d1 * sqrt_t),
        "theta": float(theta),
        "rho": float(rho),
    }

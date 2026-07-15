"""Monte Carlo option pricing toolkit.

Vectorised GBM simulation, risk-neutral Monte Carlo pricing with confidence
intervals, variance-reduction techniques (antithetic and control variates),
finite-difference Greeks, and closed-form Black-Scholes benchmarks.
"""

from .black_scholes import bs_greeks, bs_price
from .gbm import paths_from_normals, simulate_gbm_paths
from .greeks import mc_greeks
from .payoffs import (
    asian_arithmetic_call,
    european_call,
    european_put,
    up_and_out_call,
)
from .pricing import (
    MCResult,
    discount,
    mc_estimate,
    price_antithetic,
    price_option,
    price_with_control_variate,
)

__version__ = "1.0.0"

__all__ = [
    "MCResult",
    "asian_arithmetic_call",
    "bs_greeks",
    "bs_price",
    "discount",
    "european_call",
    "european_put",
    "mc_estimate",
    "mc_greeks",
    "paths_from_normals",
    "price_antithetic",
    "price_option",
    "price_with_control_variate",
    "simulate_gbm_paths",
    "up_and_out_call",
]

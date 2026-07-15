"""Tests for the Monte Carlo engine: convergence to Black-Scholes,
martingale property, variance reduction, and exotic-payoff sanity checks."""

import numpy as np
import pytest

from mc_pricing import (
    asian_arithmetic_call,
    bs_price,
    discount,
    european_call,
    european_put,
    mc_estimate,
    price_antithetic,
    price_option,
    price_with_control_variate,
    simulate_gbm_paths,
    up_and_out_call,
)

S0, K, R, SIGMA, T = 100.0, 105.0, 0.05, 0.20, 1.0


def test_paths_shape_start_and_positivity():
    paths = simulate_gbm_paths(S0, R, SIGMA, T, n_steps=10, n_paths=500, seed=1)
    assert paths.shape == (500, 11)
    assert np.allclose(paths[:, 0], S0)
    assert (paths > 0).all()


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        simulate_gbm_paths(S0, R, SIGMA, T, n_steps=0, n_paths=10)


def test_discounted_terminal_price_is_martingale():
    # Under the risk-neutral measure, E[exp(-rT) S_T] = S0.
    paths = simulate_gbm_paths(S0, R, SIGMA, T, 1, 200_000, seed=2)
    res = mc_estimate(discount(paths[:, -1], R, T))
    assert abs(res.price - S0) < 4 * res.std_error


def test_mc_call_matches_black_scholes():
    res = price_option(european_call, S0, R, SIGMA, T, 1, 200_000, seed=3, strike=K)
    assert abs(res.price - bs_price(S0, K, R, SIGMA, T, "call")) < 4 * res.std_error


def test_mc_put_matches_black_scholes():
    res = price_option(european_put, S0, R, SIGMA, T, 1, 200_000, seed=3, strike=K)
    assert abs(res.price - bs_price(S0, K, R, SIGMA, T, "put")) < 4 * res.std_error


def test_put_call_parity_on_common_paths():
    paths = simulate_gbm_paths(S0, R, SIGMA, T, 1, 100_000, seed=4)
    diff = discount(european_call(paths, K) - european_put(paths, K), R, T)
    res = mc_estimate(diff)
    assert abs(res.price - (S0 - K * np.exp(-R * T))) < 4 * res.std_error


def test_antithetic_reduces_standard_error():
    plain = price_option(european_call, S0, R, SIGMA, T, 1, 50_000, seed=5, strike=K)
    anti = price_antithetic(european_call, S0, R, SIGMA, T, 1, 50_000, seed=5, strike=K)
    assert anti.std_error < plain.std_error


def test_control_variate_reduces_standard_error():
    plain = price_option(european_call, S0, R, SIGMA, T, 1, 50_000, seed=6, strike=K)
    cv = price_with_control_variate(
        european_call, S0, R, SIGMA, T, 1, 50_000, seed=6, strike=K
    )
    # For vanilla calls the payoff is highly correlated with S_T,
    # so the reduction should be strong.
    assert cv.std_error < 0.5 * plain.std_error


def test_barrier_never_exceeds_vanilla():
    paths = simulate_gbm_paths(S0, R, SIGMA, T, 252, 20_000, seed=7)
    vanilla = mc_estimate(discount(european_call(paths, K), R, T)).price
    barrier = mc_estimate(discount(up_and_out_call(paths, K, barrier=130.0), R, T)).price
    assert barrier <= vanilla


def test_barrier_below_strike_raises():
    paths = simulate_gbm_paths(S0, R, SIGMA, T, 10, 100, seed=7)
    with pytest.raises(ValueError):
        up_and_out_call(paths, strike=K, barrier=K - 1.0)


def test_asian_call_cheaper_than_european():
    # The arithmetic average has lower volatility than the terminal price.
    paths = simulate_gbm_paths(S0, R, SIGMA, T, 252, 50_000, seed=8)
    euro = mc_estimate(discount(european_call(paths, K), R, T)).price
    asian = mc_estimate(discount(asian_arithmetic_call(paths, K), R, T)).price
    assert asian < euro

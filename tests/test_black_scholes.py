"""Tests for the closed-form Black-Scholes benchmark."""

import numpy as np
import pytest

from mc_pricing import bs_greeks, bs_price


def test_hull_textbook_values():
    # J. Hull, "Options, Futures, and Other Derivatives":
    # S0=42, K=40, r=10%, sigma=20%, T=0.5  ->  call = 4.76, put = 0.81
    assert bs_price(42, 40, 0.10, 0.20, 0.5, "call") == pytest.approx(4.76, abs=0.01)
    assert bs_price(42, 40, 0.10, 0.20, 0.5, "put") == pytest.approx(0.81, abs=0.01)


def test_put_call_parity_closed_form():
    s0, k, r, sigma, t = 100.0, 105.0, 0.05, 0.20, 1.0
    call = bs_price(s0, k, r, sigma, t, "call")
    put = bs_price(s0, k, r, sigma, t, "put")
    assert call - put == pytest.approx(s0 - k * np.exp(-r * t), abs=1e-10)


def test_greeks_sanity():
    g = bs_greeks(100, 105, 0.05, 0.20, 1.0, "call")
    assert 0.0 < g["delta"] < 1.0
    assert g["gamma"] > 0.0
    assert g["vega"] > 0.0
    g_put = bs_greeks(100, 105, 0.05, 0.20, 1.0, "put")
    assert -1.0 < g_put["delta"] < 0.0


def test_invalid_option_type():
    with pytest.raises(ValueError):
        bs_price(100, 100, 0.05, 0.20, 1.0, "straddle")

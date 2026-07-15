"""Interactive Monte Carlo option pricer.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from mc_pricing import (
    asian_arithmetic_call,
    bs_price,
    discount,
    european_call,
    european_put,
    mc_estimate,
    simulate_gbm_paths,
    up_and_out_call,
)

st.set_page_config(page_title="Monte Carlo Option Pricer", page_icon="📈", layout="wide")

st.title("📈 Monte Carlo Option Pricing Simulator")
st.caption(
    "Risk-neutral GBM simulation · 95% confidence intervals · Black–Scholes benchmark"
)

with st.sidebar:
    st.header("Market")
    s0 = st.number_input("Spot price S₀", min_value=1.0, max_value=10_000.0, value=100.0)
    strike = st.number_input("Strike K", min_value=1.0, max_value=10_000.0, value=105.0)
    rate = st.slider("Risk-free rate r", 0.0, 0.15, 0.05, 0.005, format="%.3f")
    sigma = st.slider("Volatility σ", 0.05, 0.80, 0.20, 0.01)
    maturity = st.slider("Maturity T (years)", 0.1, 5.0, 1.0, 0.1)

    st.header("Simulation")
    n_paths = st.select_slider(
        "Number of paths",
        options=[1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000],
        value=50_000,
    )
    n_steps = st.select_slider("Steps per path", options=[12, 52, 126, 252], value=252)
    seed = int(st.number_input("Random seed", value=42, step=1))

    st.header("Option")
    option = st.selectbox(
        "Type",
        ["European call", "European put", "Asian arithmetic call", "Up-and-out barrier call"],
    )
    barrier = (
        st.number_input("Barrier B", min_value=strike + 1.0, value=max(130.0, strike + 10.0))
        if option == "Up-and-out barrier call"
        else None
    )


@st.cache_data(show_spinner="Simulating paths…")
def get_paths(s0, rate, sigma, maturity, n_steps, n_paths, seed):
    return simulate_gbm_paths(s0, rate, sigma, maturity, n_steps, n_paths, seed=seed)


paths = get_paths(s0, rate, sigma, maturity, n_steps, n_paths, seed)

if option == "European call":
    payoffs = european_call(paths, strike)
    benchmark = bs_price(s0, strike, rate, sigma, maturity, "call")
elif option == "European put":
    payoffs = european_put(paths, strike)
    benchmark = bs_price(s0, strike, rate, sigma, maturity, "put")
elif option == "Asian arithmetic call":
    payoffs = asian_arithmetic_call(paths, strike)
    benchmark = None
else:
    payoffs = up_and_out_call(paths, strike, barrier)
    benchmark = None

res = mc_estimate(discount(payoffs, rate, maturity))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Monte Carlo price", f"{res.price:.4f}")
c2.metric("95% CI half-width", f"± {1.96 * res.std_error:.4f}")
c3.metric("Black–Scholes", f"{benchmark:.4f}" if benchmark is not None else "n/a (exotic)")
c4.metric("|error|", f"{abs(res.price - benchmark):.4f}" if benchmark is not None else "—")

left, right = st.columns(2)

with left:
    st.subheader(f"Simulated paths ({min(150, n_paths)} of {n_paths:,})")
    t = np.linspace(0.0, maturity, n_steps + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i in range(min(150, n_paths)):
        ax.plot(t, paths[i], lw=0.6, alpha=0.35)
    ax.axhline(strike, ls="--", color="crimson", lw=1.2, label=f"Strike K = {strike:g}")
    if barrier is not None:
        ax.axhline(barrier, ls="--", color="black", lw=1.2, label=f"Barrier B = {barrier:g}")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Stock price")
    ax.legend(frameon=False)
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Discounted payoff distribution")
    fig2, ax2 = plt.subplots(figsize=(7, 4.2))
    ax2.hist(
        np.exp(-rate * maturity) * payoffs, bins=60, color="#1f3b73", alpha=0.75
    )
    ax2.axvline(res.price, color="crimson", ls="--", lw=1.4, label=f"MC price = {res.price:.3f}")
    ax2.set_xlabel("Discounted payoff")
    ax2.set_ylabel("Count")
    ax2.legend(frameon=False)
    st.pyplot(fig2)
    plt.close(fig2)

st.caption(
    f"Standard error = {res.std_error:.5f}: the estimator converges at O(1/√N). "
    f"Prices are risk-neutral expectations of the payoff, discounted at r = {rate:.1%}."
)

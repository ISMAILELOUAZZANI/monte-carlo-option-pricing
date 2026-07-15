#!/usr/bin/env python3
"""End-to-end Monte Carlo option pricing study.

Simulates risk-neutral GBM paths, prices European and exotic options with
95% confidence intervals, benchmarks against the Black-Scholes closed form,
compares variance-reduction techniques, estimates Greeks, and saves all
figures to ``results/``.

Usage
-----
    python run_simulation.py
    python run_simulation.py --s0 120 --strike 110 --sigma 0.35 --paths 250000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from mc_pricing import (
    asian_arithmetic_call,
    bs_greeks,
    bs_price,
    discount,
    european_call,
    european_put,
    mc_estimate,
    mc_greeks,
    price_antithetic,
    price_option,
    price_with_control_variate,
    simulate_gbm_paths,
    up_and_out_call,
)
from mc_pricing.plots import (
    plot_barrier_paths,
    plot_convergence,
    plot_paths,
    plot_terminal_distribution,
    plot_variance_reduction,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--s0", type=float, default=100.0, help="spot price (default 100)")
    p.add_argument("--strike", type=float, default=105.0, help="strike (default 105)")
    p.add_argument("--rate", type=float, default=0.05, help="risk-free rate (default 0.05)")
    p.add_argument("--sigma", type=float, default=0.20, help="volatility (default 0.20)")
    p.add_argument("--maturity", type=float, default=1.0, help="maturity in years (default 1)")
    p.add_argument("--paths", type=int, default=100_000, help="number of paths (default 100000)")
    p.add_argument("--steps", type=int, default=252, help="steps per path (default 252)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--outdir", default="results", help="output directory for figures")
    return p.parse_args()


def fmt(res) -> str:
    return f"{res.price:8.4f} +/- {1.96 * res.std_error:6.4f}"


def main() -> None:
    a = parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    s0, k, r, sig, T = a.s0, a.strike, a.rate, a.sigma, a.maturity
    n_paths, n_steps, seed = a.paths, a.steps, a.seed
    barrier = 1.30 * s0

    t_start = time.perf_counter()
    print("=" * 72)
    print(" MONTE CARLO OPTION PRICING SIMULATOR")
    print(
        f" S0={s0:g}  K={k:g}  r={r:.2%}  sigma={sig:.2%}  T={T:g}y"
        f"  |  N={n_paths:,} paths x {n_steps} steps  (seed={seed})"
    )
    print("=" * 72)

    # ------------------------------------------------------------------ [1/6]
    tic = time.perf_counter()
    paths = simulate_gbm_paths(s0, r, sig, T, n_steps, n_paths, seed=seed)
    print(f"\n[1/6] Simulated {n_paths:,} GBM paths in {time.perf_counter() - tic:.2f}s")

    # ------------------------------------------------------------------ [2/6]
    call = mc_estimate(discount(european_call(paths, k), r, T))
    put = mc_estimate(discount(european_put(paths, k), r, T))
    bs_c = bs_price(s0, k, r, sig, T, "call")
    bs_p = bs_price(s0, k, r, sig, T, "put")

    def check(res, ref) -> str:
        return "inside 95% CI [OK]" if res.ci_low <= ref <= res.ci_high else "outside CI"

    print("\n[2/6] European options vs Black-Scholes")
    print(f"      Call  MC = {fmt(call)}   BS = {bs_c:.4f}   |err| = {abs(call.price - bs_c):.4f}  {check(call, bs_c)}")
    print(f"      Put   MC = {fmt(put)}   BS = {bs_p:.4f}   |err| = {abs(put.price - bs_p):.4f}  {check(put, bs_p)}")
    parity = (call.price - put.price) - (s0 - k * np.exp(-r * T))
    print(f"      Put-call parity residual: {parity:+.4f}")

    # ------------------------------------------------------------------ [3/6]
    # A single exact step suffices for the European payoff (terminal-only).
    print(f"\n[3/6] Variance reduction (European call, equal budget N={n_paths:,})")
    std = price_option(european_call, s0, r, sig, T, n_steps=1, n_paths=n_paths, seed=seed, strike=k)
    anti = price_antithetic(european_call, s0, r, sig, T, n_steps=1, n_paths=n_paths, seed=seed, strike=k)
    cv = price_with_control_variate(european_call, s0, r, sig, T, n_steps=1, n_paths=n_paths, seed=seed, strike=k)

    vr_labels = ["Standard MC", "Antithetic variates", "Control variate"]
    vr_results = [std, anti, cv]
    for lbl, res in zip(vr_labels, vr_results):
        factor = (std.std_error / res.std_error) ** 2
        print(f"      {lbl:<20} price = {res.price:.4f}   SE = {res.std_error:.4f}   variance / {factor:5.1f}")

    # ------------------------------------------------------------------ [4/6]
    print("\n[4/6] Exotic options (no closed form -> Monte Carlo required)")
    asian = mc_estimate(discount(asian_arithmetic_call(paths, k), r, T))
    barr = mc_estimate(discount(up_and_out_call(paths, k, barrier), r, T))
    print(f"      Asian arithmetic call        MC = {fmt(asian)}")
    print(f"      Up-and-out call (B={barrier:g})   MC = {fmt(barr)}")

    # ------------------------------------------------------------------ [5/6]
    print("\n[5/6] Greeks (central differences + common random numbers)")
    g_mc = mc_greeks(european_call, s0, r, sig, T, n_steps=1, n_paths=400_000, seed=seed, strike=k)
    g_bs = bs_greeks(s0, k, r, sig, T, "call")
    print(f"      {'':6} {'Monte Carlo':>12} {'Black-Scholes':>14}")
    for greek in ("delta", "gamma", "vega"):
        print(f"      {greek:<6} {g_mc[greek]:>12.4f} {g_bs[greek]:>14.4f}")

    # ------------------------------------------------------------------ [6/6]
    print("\n[6/6] Generating figures...")
    plot_paths(paths, T, k, out / "gbm_paths.png")
    plot_terminal_distribution(paths[:, -1], s0, k, r, sig, T, out / "terminal_distribution.png")

    big = simulate_gbm_paths(s0, r, sig, T, 1, 500_000, seed=seed + 1)
    plot_convergence(discount(european_call(big, k), r, T), bs_c, out / "convergence.png")

    plot_variance_reduction(vr_labels, [res.std_error for res in vr_results], out / "variance_reduction.png")
    plot_barrier_paths(paths[:4000], T, k, barrier, out / "barrier_paths.png")

    print(f"      5 figures saved to {out.resolve()}")
    print(f"\nTotal runtime: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()

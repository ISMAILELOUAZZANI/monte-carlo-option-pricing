"""Figure generation for the Monte Carlo pricing study (headless backend)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

PALETTE = {
    "navy": "#1f3b73",
    "crimson": "#d1495b",
    "teal": "#2a9d8f",
    "amber": "#e9963e",
    "grey": "#6c757d",
}

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
    }
)


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.3, lw=0.6)


def plot_paths(paths, maturity, strike, out, n_show: int = 120) -> None:
    """Spaghetti plot of a sample of simulated paths + empirical mean."""
    t = np.linspace(0.0, maturity, paths.shape[1])
    n_show = min(n_show, len(paths))

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_show))
    for i in range(n_show):
        ax.plot(t, paths[i], lw=0.7, alpha=0.45, color=colors[i])
    ax.plot(t, paths.mean(axis=0), color="black", lw=2.2, label="Empirical mean")
    ax.axhline(
        strike, ls="--", lw=1.4, color=PALETTE["crimson"], label=f"Strike K = {strike:g}"
    )
    _style(
        ax,
        f"Geometric Brownian Motion \u2014 {len(paths):,} simulated paths "
        f"(showing {n_show})",
        "Time (years)",
        "Stock price",
    )
    ax.legend(frameon=False)
    fig.savefig(out)
    plt.close(fig)


def plot_terminal_distribution(terminal, s0, strike, r, sigma, maturity, out) -> None:
    """Histogram of simulated terminal prices vs the theoretical log-normal."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(
        terminal,
        bins=90,
        density=True,
        color=PALETTE["navy"],
        alpha=0.55,
        edgecolor="white",
        lw=0.2,
        label="Simulated $S_T$",
    )
    x = np.linspace(float(terminal.min()), float(np.quantile(terminal, 0.999)), 400)
    shape = sigma * np.sqrt(maturity)
    scale = s0 * np.exp((r - 0.5 * sigma**2) * maturity)
    ax.plot(
        x,
        stats.lognorm.pdf(x, s=shape, scale=scale),
        color=PALETTE["amber"],
        lw=2.4,
        label="Log-normal density (theory)",
    )
    ax.axvline(
        strike, ls="--", color=PALETTE["crimson"], lw=1.4, label=f"Strike K = {strike:g}"
    )
    _style(
        ax,
        "Terminal price distribution: simulation matches theory",
        "Terminal price $S_T$",
        "Density",
    )
    ax.legend(frameon=False)
    fig.savefig(out)
    plt.close(fig)


def plot_convergence(disc_payoffs, reference, out, start: int = 200) -> None:
    """Running MC estimate with 95% band vs the Black-Scholes reference."""
    n = np.arange(1, len(disc_payoffs) + 1, dtype=float)
    csum = np.cumsum(disc_payoffs)
    csum2 = np.cumsum(disc_payoffs**2)
    mean = csum / n
    var = np.maximum((csum2 - n * mean**2) / np.maximum(n - 1.0, 1.0), 0.0)
    se = np.sqrt(var / n)

    sl = slice(start, None)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(
        n[sl],
        (mean - 1.96 * se)[sl],
        (mean + 1.96 * se)[sl],
        color=PALETTE["navy"],
        alpha=0.18,
        label="95% confidence band",
    )
    ax.plot(n[sl], mean[sl], color=PALETTE["navy"], lw=1.6, label="Monte Carlo estimate")
    ax.axhline(
        reference,
        color=PALETTE["crimson"],
        ls="--",
        lw=1.6,
        label=f"Black\u2013Scholes = {reference:.4f}",
    )
    ax.set_xscale("log")
    _style(
        ax,
        "Convergence of the Monte Carlo estimator \u2014 $O(1/\\sqrt{N})$",
        "Number of simulated paths (log scale)",
        "Call price",
    )
    ax.legend(frameon=False)
    fig.savefig(out)
    plt.close(fig)


def plot_variance_reduction(labels, std_errors, out) -> None:
    """Standard errors of the three estimators at an equal path budget."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = [PALETTE["grey"], PALETTE["teal"], PALETTE["amber"]]
    bars = ax.bar(labels, std_errors, color=colors[: len(labels)], width=0.55)

    base = std_errors[0]
    for bar, se in zip(bars, std_errors):
        factor = (base / se) ** 2
        note = f"SE = {se:.4f}"
        if se != base:
            note += f"\nvariance \u00f7 {factor:.1f}"
        ax.annotate(
            note,
            (bar.get_x() + bar.get_width() / 2, se),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(std_errors) * 1.4)
    _style(
        ax,
        "Variance reduction at equal budget",
        "",
        "Standard error of the price estimate",
    )
    fig.savefig(out)
    plt.close(fig)


def plot_barrier_paths(paths, maturity, strike, barrier, out, n_show: int = 80) -> None:
    """Knocked-out vs surviving paths for an up-and-out barrier call."""
    t = np.linspace(0.0, maturity, paths.shape[1])
    knocked = paths.max(axis=1) >= barrier

    quota_ko = n_show // 3
    quota_alive = n_show - quota_ko
    shown_ko = shown_alive = 0

    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(len(paths)):
        if shown_ko >= quota_ko and shown_alive >= quota_alive:
            break
        if knocked[i] and shown_ko < quota_ko:
            ax.plot(t, paths[i], lw=0.8, alpha=0.55, color=PALETTE["crimson"])
            shown_ko += 1
        elif not knocked[i] and shown_alive < quota_alive:
            ax.plot(t, paths[i], lw=0.7, alpha=0.40, color=PALETTE["teal"])
            shown_alive += 1

    ax.axhline(barrier, ls="--", color="black", lw=1.5)
    ax.axhline(strike, ls=":", color=PALETTE["grey"], lw=1.2)

    handles = [
        Line2D([0], [0], color=PALETTE["teal"], lw=1.6, label="Surviving paths"),
        Line2D([0], [0], color=PALETTE["crimson"], lw=1.6, label="Knocked-out paths"),
        Line2D([0], [0], color="black", ls="--", lw=1.4, label=f"Barrier B = {barrier:g}"),
        Line2D([0], [0], color=PALETTE["grey"], ls=":", lw=1.2, label=f"Strike K = {strike:g}"),
    ]
    ax.legend(handles=handles, frameon=False)
    _style(
        ax,
        "Up-and-out barrier call \u2014 paths touching the barrier pay zero",
        "Time (years)",
        "Stock price",
    )
    fig.savefig(out)
    plt.close(fig)

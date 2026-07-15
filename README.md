<div align="center">

# Monte Carlo Option Pricing Simulator

**Simulating 100,000+ stock price paths to price European & exotic options — validated against Black-Scholes.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![CI](https://github.com/ISMAILELOUAZZANI/monte-carlo-option-pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/ISMAILELOUAZZANI/monte-carlo-option-pricing/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="results/gbm_paths.png" alt="Simulated GBM paths" width="720"/>

</div>

---

## Highlights

- **Vectorized GBM engine** — 100,000 paths × 252 daily steps simulated in ~7 s with pure NumPy (exact log-Euler scheme, no discretization bias).
- **Validated pricing** — Monte Carlo estimates match the Black-Scholes closed form within the 95% confidence interval (15 automated tests, run in CI).
- **Variance reduction** — antithetic variates and a control variate (discounted terminal price) cut estimator variance by up to **~5×** at equal budget.
- **Exotic options** — path-dependent Asian and up-and-out barrier calls, where no closed form exists and Monte Carlo is the tool of choice.
- **Greeks** — Δ, Γ, vega via central finite differences with common random numbers, matching analytic values to 3 decimals.
- **Interactive demo** — a Streamlit app to explore parameters live.

## Methodology

Under the risk-neutral measure, the stock follows a geometric Brownian motion:

$$dS_t = r\,S_t\,dt + \sigma\,S_t\,dW_t$$

which admits the exact solution used at each time step (no Euler discretization error):

$$S_{t+\Delta t} = S_t \exp\!\Big[\big(r - \tfrac{1}{2}\sigma^2\big)\Delta t + \sigma\sqrt{\Delta t}\,Z\Big],\qquad Z \sim \mathcal{N}(0,1)$$

The option price is the discounted expected payoff, estimated over $N$ simulated paths:

$$\hat V_N = e^{-rT}\,\frac{1}{N}\sum_{i=1}^{N} \text{payoff}\big(S^{(i)}\big),\qquad \text{SE} = \frac{s_N}{\sqrt{N}}$$

The estimator converges at rate $\mathcal{O}(1/\sqrt{N})$ — halving the error costs 4× more paths, which is exactly why variance-reduction techniques matter.

## Results

Default setup: `S0=100, K=105, r=5%, σ=20%, T=1y, N=100,000 paths × 252 steps, seed=42`.

### European options vs Black-Scholes

| Option | Monte Carlo (±95% CI) | Black-Scholes | \|error\| |
|---|---|---|---|
| Call | 8.0488 ± 0.0825 | 8.0214 | 0.0274 ✅ inside CI |
| Put  | 7.8897 ± 0.0642 | 7.9004 | 0.0108 ✅ inside CI |

Put-call parity residual on common paths: `+0.038` (within Monte Carlo noise).

<div align="center"><img src="results/convergence.png" alt="Convergence of the MC estimator" width="720"/></div>

### Variance reduction (equal budget, N = 100,000)

| Estimator | Price | Std. error | Variance ÷ |
|---|---|---|---|
| Standard MC | 8.0062 | 0.0419 | 1.0× |
| Antithetic variates | 8.0369 | 0.0333 | 1.6× |
| Control variate ($e^{-rT}S_T$) | 8.0463 | **0.0191** | **4.8×** |

<div align="center"><img src="results/variance_reduction.png" alt="Variance reduction comparison" width="640"/></div>

### Exotic options (no closed form)

| Option | Monte Carlo (±95% CI) |
|---|---|
| Asian arithmetic call | 3.5358 ± 0.0401 |
| Up-and-out call (barrier B = 130) | 2.1345 ± 0.0291 |

<div align="center"><img src="results/barrier_paths.png" alt="Barrier option: knocked-out vs surviving paths" width="720"/></div>

### Greeks — finite differences + common random numbers

| Greek | Monte Carlo | Black-Scholes |
|---|---|---|
| Delta | 0.5416 | 0.5422 |
| Gamma | 0.0199 | 0.0198 |
| Vega  | 39.7251 | 39.6705 |

## Quickstart

```bash
git clone https://github.com/ISMAILELOUAZZANI/monte-carlo-option-pricing.git
cd monte-carlo-option-pricing
pip install -r requirements.txt

# Full simulation report + figures in results/
python run_simulation.py

# Custom scenario
python run_simulation.py --s0 120 --strike 110 --sigma 0.35 --paths 250000

# Interactive app
streamlit run app.py

# Test suite (15 tests)
pytest -q
```

## Project structure

```
monte-carlo-option-pricing/
├── mc_pricing/
│   ├── gbm.py             # Vectorized GBM path simulation (exact scheme, antithetic option)
│   ├── black_scholes.py   # Closed-form prices & Greeks (validation benchmark)
│   ├── payoffs.py         # European, Asian, up-and-out barrier payoffs
│   ├── pricing.py         # MC estimator, 95% CIs, antithetic & control variates
│   ├── greeks.py          # Finite-difference Greeks with common random numbers
│   └── plots.py           # Publication-quality figures
├── tests/                 # 15 pytest tests (pricing accuracy, parity, variance reduction)
├── run_simulation.py      # CLI entry point — full report
├── app.py                 # Streamlit interactive demo
└── .github/workflows/ci.yml
```

## References

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities.* Journal of Political Economy.
- Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering.* Springer.
- Hull, J. C. *Options, Futures, and Other Derivatives.* Pearson.

## License

MIT © 2026 Ismail El Ouazzani

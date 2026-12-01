<p align="center">
  <img src="assets/banner.svg" alt="QuantLab Banner" width="100%" />
</p>

<h1 align="center">QuantLab</h1>

<p align="center">
  <strong>Event-Driven Quantitative Research &amp; Strategy Backtesting Terminal with Strict Look-Ahead, Survivorship, and Train-Test Leakage Prevention.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/NumPy%20%7C%20SciPy%20%7C%20Sklearn-Quant-10b981" alt="Quant Stack" />
  <img src="https://img.shields.io/badge/React-18%20%2B%20TypeScript-3178C6?logo=react&logoColor=white" alt="React TypeScript" />
  <img src="https://img.shields.io/badge/License-MIT-22c55e" alt="MIT License" />
</p>

> **Important Disclaimer**: All built-in datasets (`SYN_*`) and simulated strategy/paper-trading metrics are strictly for quantitative research and educational validation. Simulated returns do not represent actual live trading performance or investment advice.

---

## Terminal Preview

<p align="center">
  <img src="assets/terminal_overview.png" alt="QuantLab Backtest and Walk-Forward Terminal" width="100%" />
</p>

---

## Key Features & Methodological Guards

- **Event-Driven Causal Backtester**: Signals evaluated at bar $t$ close queue `PendingOrder`s executed strictly at bar $t+1$ open (`tests/test_quantlab_bias_and_api.py::test_zero_lookahead_bias_invariant` proves perturbing future bars $> T$ leaves trades $\le T$ identical).
- **Survivorship-Aware Universe**: Tracks asset listing/delisting windows (`SYN_DELIST` delists mid-sample and emits `DELIST_EXIT` liquidation rather than disappearing retroactively).
- **Transaction Costs & Volatility Slippage**: Configurable bps commission plus volatility-scaled slippage on every fill.
- **Strategies**: Dual-EMA Momentum, Bollinger Z-Score Mean Reversion, and Pairs Statistical Arbitrage.
- **Statistical Arbitrage Research**: OLS hedge ratio $\beta$, Ornstein-Uhlenbeck half-life $\tau = -\ln(2)/\ln(\phi)$, and AR(1) stationarity $t$-statistic.
- **Zero-Leakage ML Market Regimes**: `StandardScaler` + `GaussianMixture` fit strictly on in-sample `[0 : train_end]` and evaluated out-of-sample.
- **Walk-Forward Validation & Portfolio Optimization**: Multi-fold out-of-sample parameter selection plus SLSQP shrinkage-covariance Max-Sharpe, Min-Variance, and Risk-Parity weights.
- **Block-Bootstrap Monte Carlo & Paper Trading Desk**: 500-path P5/P50/P95 wealth fan, 95% VaR/CVaR, and interactive paper ledger.

---

## Architecture

```mermaid
flowchart LR
    Data["CSV / Multi-Regime Synthetic Universe"] --> Ind["Causal Indicators (t <= now)"]
    Ind --> Strat["Momentum / Mean-Rev / Stat-Arb"]
    Ind --> Regime["Causal ML Regime Classifier"]
    Strat --> BT["Event-Driven Engine<br/>(Bar t Signal -> Bar t+1 Fill + Friction)"]
    BT --> Metrics["Sharpe · Sortino · Calmar · MaxDD"]
    BT --> WF["Walk-Forward Validation"]
    BT --> MC["Block-Bootstrap Monte Carlo VaR/CVaR"]
    Data --> Opt["Markowitz & Risk-Parity Optimizer"]
    BT --> UI["React + TypeScript Quantitative Terminal"]
```

---

## Quick Start

```bash
git clone https://github.com/Saketh1966/quantlab.git
cd quantlab

python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cd frontend
npm install
npm run build
cd ..

uvicorn quantlab.main:app --host 127.0.0.1 --port 8003
```

Open `http://127.0.0.1:8003`.

---

## Measured Benchmark Results

Executed via `python benchmarks/run_benchmarks.py` on 600 business-day synthetic multi-regime assets:

| Operation | Measured Latency / Output |
|---|---|
| **3-Asset Event-Driven Backtest (600 bars)** | **59.98 ms** (`Sharpe: -0.319` simulated) |
| **4-Fold Walk-Forward Validation** | **182.25 ms** |
| **500-Path Block-Bootstrap Monte Carlo (126d)** | **48.03 ms** (`VaR95: -20.65%`, `CVaR95: -25.75%`) |

---

## Testing

```bash
pytest -v
```

Verifies zero look-ahead bias under future price shocks, survivorship delisting liquidation, zero train-test leakage in regime clustering, and all FastAPI analytics & paper-trading endpoints.

## Documentation

- [Product Requirements Document](docs/PRD.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Comprehensive Interview Guide (30+ Q&A)](docs/INTERVIEW_GUIDE.md)

## License

[MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

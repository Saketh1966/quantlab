# Product Requirements Document (PRD) — QuantLab

## 1. Problem Statement
Retail and student quantitative research scripts frequently suffer from silent methodological flaws that invalidate strategy results:
1. **Look-Ahead Bias**: Vectorized `df['ret'] * df['signal']` mistakes leak bar $t$ close prices into bar $t$ execution.
2. **Train-Test Leakage**: Normalizing features or fitting regime classifiers on the entire time series before splitting leaks future volatility/mean into historical trades.
3. **Survivorship & Friction Omissions**: Ignoring transaction costs, slippage, and universe membership overstates Sharpe ratios.

## 2. Target Users
- **Quantitative Researchers & Finance Students**: Prototype, backtest, walk-forward validate, and stress-test systematic strategies with strict causal guarantees.
- **ML Engineers in Finance**: Experiment with causal market regime classification, statistical arbitrage cointegration, and Markowitz/risk-parity allocation.

## 3. Core Capabilities & Bias Guards
1. **Event-Driven Causal Backtester**: Strict `MarketEvent -> SignalEvent -> OrderEvent -> FillEvent` loop where signals generated on bar $t$ close execute only at bar $t+1$ open with commission + volatility-scaled slippage.
2. **Survivorship-Aware Universe Handling**: Supports asset `listed_from` / `delisted_at` windows so delisted instruments exit positions cleanly at final available bar rather than vanishing retroactively.
3. **Statistical Indicators & Stat-Arb Research**: SMA, EMA, RSI, Bollinger Bands, ATR, Z-Score, OLS hedge ratio $\beta$, spread half-life, and cointegration t-statistic (`statsmodels`/NumPy/SciPy).
4. **Causal ML Market Regime Classifier**: Fits StandardScaler + GaussianMixture/Logistic classifier strictly inside past training windows ($t \le t_{\text{train}}$) and predicts out-of-sample regimes (`low_vol_bull`, `sideways`, `high_vol_stress`).
5. **Walk-Forward Validation, Portfolio Optimization & Monte Carlo**: Anchored/rolling out-of-sample evaluation, shrinkage Markowitz / Risk-Parity optimization, and block-bootstrap Monte Carlo VaR/CVaR simulations.
6. **Paper Trading Simulator & Terminal UI**: Interactive paper-trading order blotter + equity/drawdown/regime/Monte-Carlo React research terminal.

*Disclaimer: All backtest metrics, synthetic market datasets, and paper trading simulations are research tools only and do not represent actual trading performance or investment advice.*

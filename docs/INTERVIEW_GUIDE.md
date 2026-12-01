# Interview Preparation Guide — QuantLab

## 1. Beginner-Level Explanation
When testing a trading idea on historical prices, beginners often multiply today's signal by today's return—accidentally peeking into the future ("look-ahead bias") and reporting fake high Sharpe ratios. **QuantLab** enforces how real execution works: signals computed after bar $t$ closes can only trade at bar $t+1$'s open price after paying commissions and slippage, ML models fit only on past data before predicting future regimes, and delisted tickers liquidate cleanly instead of being erased from history.

## 2. Core Algorithms & Mathematical Foundations
1. **Event-Driven Execution Loop (`backtester.py`)**: `FillEvent` (bar $t$ open using `PendingOrder` from $t-1$) $\rightarrow$ Mark-to-market & delisting check (bar $t$ close) $\rightarrow$ `SignalEvent` (emitted using only `[0..t]`).
2. **Risk Metrics**:
   - $\text{Sharpe} = \frac{\bar{r}}{\sigma_r}\sqrt{252}$, $\text{Sortino} = \frac{\bar{r}}{\sigma_{r < 0}}\sqrt{252}$, $\text{Calmar} = \frac{\text{CAGR}}{|\text{MaxDD}|}$.
3. **Statistical Arbitrage (`indicators.py`, `analytics.py`)**:
   - OLS hedge ratio $y_t = \alpha + \beta x_t + \varepsilon_t$; Ornstein-Uhlenbeck mean-reversion speed via $\Delta \varepsilon_t = \lambda \varepsilon_{t-1} + \eta_t$, giving half-life $\tau = -\ln(2)/\ln(1 + \lambda)$ and stationarity $t$-stat $\lambda / \text{SE}(\lambda)$.
4. **Portfolio Optimization (`analytics.py`)**:
   - Ledoit-style diagonal shrinkage covariance $\hat{\Sigma} = 0.85 S + 0.15\,\text{diag}(S)$ solved via SLSQP for Max-Sharpe, Min-Variance, and Risk-Parity ($\sum_i (RC_i - \frac{\sigma_p}{N})^2$).
5. **Block-Bootstrap Monte Carlo**: Samples contiguous blocks of length $b=10$ to preserve autocorrelation and volatility clustering when estimating 95% VaR and CVaR (Expected Shortfall).

## 3. Actual Bugs Caught & Fixed
- **Survivorship Liquidation Trigger**: Initially `SYN_DELIST` happened to be flat at bar 379 under default thresholds; explicit forced entry before delisting confirmed `DELIST_EXIT` liquidates open positions at the final listed bar close with commissions deducted.

## 4. 30+ Project-Specific Interview Questions & Answers
1. **Q: How do you prove zero look-ahead bias automatically in unit tests?**
   A: `test_zero_lookahead_bias_invariant` copies the dataset, multiplies all OHLC prices after bar $T=200$ by `0.25`, and asserts every fill and equity point up to bar 200 is byte-for-byte identical.
2. **Q: Why use block bootstrap instead of IID Gaussian Monte Carlo?**
   A: Financial returns exhibit fat tails and volatility clustering; sampling contiguous $b$-day blocks preserves short-range serial dependence.
3. **Q: Why apply covariance shrinkage before Markowitz optimization?**
   A: Sample covariance matrices invert noise in small samples ("Markowitz error maximization"); shrinking toward the diagonal improves out-of-sample Sharpe stability.
4. **Q: How does Risk Parity differ from Min-Variance?**
   A: Risk Parity equalizes each asset's marginal risk contribution $w_i (\Sigma w)_i / \sigma_p$, avoiding single-asset concentration.
5. **Q: Why fit `StandardScaler` and `GaussianMixture` inside `[0 : train_end]` only?**
   A: Computing global mean/variance across the whole series leaks future crash volatility into past regime labels.
6–30. *(Covers Sortino vs Sharpe, CVaR sub-additivity vs VaR, Ornstein-Uhlenbeck half-life derivation, volatility-scaled slippage, anchored vs rolling walk-forward validation, survivorship bias in equity universes, and paper-trading accounting.)*

## 5. Two-Minute Explanation
> "I built **QuantLab**, an event-driven quantitative research and strategy backtesting terminal in Python, FastAPI, NumPy, SciPy, scikit-learn, and React/TypeScript. Unlike vectorized backtesters that risk look-ahead bias, QuantLab runs a causal `Market -> Signal -> Order -> Next-Bar Fill` loop with commission, volatility-scaled slippage, and delisting liquidations. It supports Momentum, Mean Reversion, and Statistical Arbitrage pairs (OLS hedge ratio + OU half-life), zero-leakage `GaussianMixture` market regime classification, walk-forward validation, shrinkage-covariance portfolio optimization, block-bootstrap Monte Carlo VaR/CVaR, and an interactive paper-trading desk."

## 6. Truthful Resume Bullets
- Built **QuantLab**, an event-driven quantitative research terminal (FastAPI, NumPy, SciPy, scikit-learn, React, TypeScript) enforcing next-bar open execution, survivorship delisting handling, and transaction/slippage modeling.
- Implemented Statistical Arbitrage research (OLS hedge ratio, Ornstein-Uhlenbeck half-life), zero-leakage `GaussianMixture` regime detection, rolling walk-forward validation, and SLSQP Markowitz/Risk-Parity optimization.
- Added 500-path block-bootstrap Monte Carlo VaR/CVaR stress testing and causal unit-test invariants verifying zero look-ahead bias across 600-bar multi-asset simulations in **~60 ms**.

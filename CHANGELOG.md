# Changelog

## [0.1.0] - 2026-12-01
### Added
- Strictly causal event-driven backtester (`MarketEvent -> SignalEvent -> OrderEvent -> FillEvent`) with next-bar open fills, commission + volatility-scaled slippage, and survivorship delisting liquidation.
- Statistical arbitrage module (OLS hedge ratio, Ornstein-Uhlenbeck half-life, ADF-style AR(1) t-stat).
- Zero-leakage GaussianMixture market regime classifier, rolling walk-forward validation, Markowitz/Risk-Parity optimizer, block-bootstrap Monte Carlo VaR/CVaR, and interactive paper-trading desk.

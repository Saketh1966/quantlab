# System Architecture — QuantLab

```text
Market Data Ingestion (CSV / Synthetic Multi-Regime Generator / Universe Metadata)
        │
        ▼
Causal Feature & Indicator Engine (indicators.py — strictly causal t <= now)
        │
        ├──► Strategy Modules (strategies.py)
        │     ├── Dual-EMA / Breakout Momentum
        │     ├── Bollinger / Z-Score Mean Reversion
        │     └── Pairs Stat-Arb (OLS hedge ratio + half-life + spread Z-score)
        │
        ├──► Causal ML Regime Classifier (regime.py — fit on [0..t_split], predict out-of-sample)
        │
        ▼
Event-Driven Execution Engine (backtester.py)
  Bar t Close -> Strategy emits SignalEvent -> OrderEvent -> Bar t+1 Open FillEvent
  (Commission bps + volatility-scaled slippage + delisting liquidation)
        │
        ├──► Risk & Performance Analytics (metrics.py: Sharpe, Sortino, MaxDD, Calmar, VaR/CVaR)
        ├──► Walk-Forward Validator & Portfolio Optimizer (analytics.py: Markowitz & Risk Parity)
        ├──► Paper Trading Desk (paper_trader.py)
        │
        ▼
FastAPI Research API (/api/v1/*) + React/TypeScript Quantitative Terminal
```

# Security Policy — QuantLab
1. Market CSV uploads are parsed strictly via `pandas`/`csv` numeric schemas—never executed or `eval()`ed.
2. Backtest and paper-trading endpoints are local research simulations without live brokerage credentials.

export interface PerformanceMetrics {
  total_return_pct: number;
  cagr_pct: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  calmar_ratio: number;
  max_drawdown_pct: number;
  win_rate_pct: number;
  profit_factor: number;
  total_trades: number;
  total_friction_usd: number;
  benchmark_return_pct: number;
  benchmark_sharpe: number;
  excess_return_pct: number;
}

export interface BacktestResult {
  strategy: string;
  symbols: string[];
  is_simulated: boolean;
  disclaimer: string;
  bias_guards: Record<string, boolean>;
  metrics: PerformanceMetrics;
  equity_curve: { date: string; equity: number; benchmark: number; drawdown_pct: number }[];
  trades: { date: string; symbol: string; side: string; shares: number; exec_price: number; friction_usd: number; reason: string }[];
}

export interface WalkForwardResult {
  symbol: string;
  strategy: string;
  avg_oos_sharpe: number;
  folds: {
    fold: number;
    train_range: string;
    test_range: string;
    in_sample_sharpe: number;
    oos_sharpe: number;
    oos_return_pct: number;
    oos_max_dd_pct: number;
  }[];
}

export interface StatArbResult {
  pair: string;
  alpha: number;
  hedge_ratio_beta: number;
  half_life_bars: number;
  adf_ar1_t_stat: number;
  cointegrated_signal: boolean;
  price_correlation: number;
  series: { date: string; spread: number; zscore: number }[];
}

export interface RegimeResult {
  symbol: string;
  train_bars: number;
  out_of_sample_bars: number;
  zero_leakage_verified: boolean;
  cluster_volatility_ann: Record<string, number>;
  timeline: { date: string; close: number; regime: string; split: string }[];
}

export interface PortfolioOptResult {
  method: string;
  weights: Record<string, number>;
  in_sample_expected_return_pct: number;
  in_sample_expected_vol_pct: number;
  oos_sharpe: number;
  equal_weight_oos_sharpe: number;
}

export interface MonteCarloResult {
  simulations: number;
  horizon_days: number;
  median_terminal_usd: number;
  var_95_pct: number;
  cvar_95_pct: number;
  prob_profit_pct: number;
  fan_curve: { day: number; p05: number; p50: number; p95: number }[];
}

export interface PaperState {
  current_date: string;
  tick_index: number;
  cash_usd: number;
  total_equity_usd: number;
  total_pnl_usd: number;
  positions: { symbol: string; quantity: number; avg_cost: number; market_price: number; market_value: number; unrealized_pnl: number }[];
  quotes: Record<string, number>;
  recent_orders: { date: string; symbol: string; side: string; quantity: number; fill_price: number }[];
}

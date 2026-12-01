import type {
  BacktestResult,
  MonteCarloResult,
  PaperState,
  PortfolioOptResult,
  RegimeResult,
  StatArbResult,
  WalkForwardResult,
} from './types';

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  runBacktest: (body: { strategy: string; symbols: string[]; commission_bps: number; slippage_bps: number }) =>
    req<BacktestResult>('/api/v1/backtest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  runWalkForward: (strategy: string, symbol: string) =>
    req<WalkForwardResult>('/api/v1/walk-forward', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy, symbol, n_splits: 4 }),
    }),
  runStatArb: () =>
    req<StatArbResult>('/api/v1/stat-arb', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol_y: 'SYN_CHIP_A', symbol_x: 'SYN_CHIP_B' }),
    }),
  runRegimes: (symbol: string) =>
    req<RegimeResult>('/api/v1/regimes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, train_ratio: 0.65, n_regimes: 3 }),
    }),
  optimizePortfolio: (method: string) =>
    req<PortfolioOptResult>('/api/v1/portfolio/optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ method }),
    }),
  runMonteCarlo: (strategy: string, symbol: string) =>
    req<MonteCarloResult>('/api/v1/monte-carlo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy, symbol, simulations: 500, horizon_days: 126 }),
    }),
  getPaper: () => req<PaperState>('/api/v1/paper'),
  paperOrder: (symbol: string, side: 'buy' | 'sell', quantity: number) =>
    req<PaperState>('/api/v1/paper/order', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, side, quantity }),
    }),
  paperStep: () => req<PaperState>('/api/v1/paper/step?bars=5', { method: 'POST' }),
};

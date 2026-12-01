import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  CandlestickChart,
  GitCompare,
  Layers,
  Moon,
  PieChart,
  Play,
  ShieldCheck,
  Sun,
} from 'lucide-react';
import { api } from './api';
import type {
  BacktestResult,
  MonteCarloResult,
  PaperState,
  PortfolioOptResult,
  RegimeResult,
  StatArbResult,
  WalkForwardResult,
} from './types';

type Tab = 'backtest' | 'statarb' | 'regimes' | 'portfolio' | 'montecarlo' | 'paper';

function PolylineChart({
  seriesA,
  seriesB,
  colorA = '#10b981',
  colorB = '#38bdf8',
  height = 220,
}: {
  seriesA: number[];
  seriesB?: number[];
  colorA?: string;
  colorB?: string;
  height?: number;
}) {
  const all = seriesB ? [...seriesA, ...seriesB] : seriesA;
  const minV = Math.min(...all);
  const maxV = Math.max(...all);
  const span = Math.max(1e-6, maxV - minV);
  const w = 720;
  const toPts = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = arr.length <= 1 ? 0 : (i / (arr.length - 1)) * w;
        const y = height - 16 - ((v - minV) / span) * (height - 32);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  return (
    <svg viewBox={`0 0 ${w} ${height}`} style={{ width: '100%', height, background: 'var(--surface-2)', borderRadius: 8 }}>
      {seriesB && <polyline fill="none" stroke={colorB} strokeWidth={1.8} strokeDasharray="4 3" points={toPts(seriesB)} />}
      <polyline fill="none" stroke={colorA} strokeWidth={2.4} points={toPts(seriesA)} />
    </svg>
  );
}

export default function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [tab, setTab] = useState<Tab>('backtest');
  const [strategy, setStrategy] = useState('momentum');
  const [symbol, setSymbol] = useState('SYN_TECH_A');
  const [bt, setBt] = useState<BacktestResult | null>(null);
  const [wf, setWf] = useState<WalkForwardResult | null>(null);
  const [statArb, setStatArb] = useState<StatArbResult | null>(null);
  const [regimes, setRegimes] = useState<RegimeResult | null>(null);
  const [optMethod, setOptMethod] = useState('max_sharpe');
  const [portOpt, setPortOpt] = useState<PortfolioOptResult | null>(null);
  const [mc, setMc] = useState<MonteCarloResult | null>(null);
  const [paper, setPaper] = useState<PaperState | null>(null);
  const [paperSym, setPaperSym] = useState('SYN_SPY');
  const [paperQty, setPaperQty] = useState(25);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const runCore = useCallback(async () => {
    try {
      setError(null);
      const [b, w, sa, rg, po, m, p] = await Promise.all([
        api.runBacktest({ strategy, symbols: [symbol, 'SYN_SPY'], commission_bps: 5, slippage_bps: 3 }),
        api.runWalkForward(strategy === 'stat_arb' ? 'momentum' : strategy, symbol),
        api.runStatArb(),
        api.runRegimes('SYN_SPY'),
        api.optimizePortfolio(optMethod),
        api.runMonteCarlo(strategy === 'stat_arb' ? 'momentum' : strategy, symbol),
        api.getPaper(),
      ]);
      setBt(b);
      setWf(w);
      setStatArb(sa);
      setRegimes(rg);
      setPortOpt(po);
      setMc(m);
      setPaper(p);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load QuantLab analytics');
    }
  }, [optMethod, strategy, symbol]);

  useEffect(() => {
    void runCore();
  }, [runCore]);

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <CandlestickChart size={19} />
          </div>
          <div>
            <h1>QuantLab Terminal</h1>
            <p>Event-Driven Causal Backtester · Stat-Arb · ML Regimes · Walk-Forward · Monte Carlo</p>
          </div>
        </div>
        <div className="row">
          <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            <option value="momentum">Dual-EMA Momentum</option>
            <option value="mean_reversion">Bollinger Z-Score Mean Reversion</option>
            <option value="stat_arb">Pairs Statistical Arbitrage</option>
          </select>
          <select value={symbol} onChange={(e) => setSymbol(e.target.value)}>
            <option value="SYN_TECH_A">SYN_TECH_A (Momentum)</option>
            <option value="SYN_TECH_B">SYN_TECH_B (Mean Rev)</option>
            <option value="SYN_SPY">SYN_SPY (Market)</option>
            <option value="SYN_CHIP_A">SYN_CHIP_A (Pair Y)</option>
          </select>
          <button className="btn primary" onClick={() => void runCore()}>
            <Play size={14} /> Run Research
          </button>
          <button className="btn" onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}>
            {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
          </button>
        </div>
      </header>

      <div className="disclaimer">
        <ShieldCheck size={13} style={{ verticalAlign: 'middle', marginRight: 6 }} />
        <strong>Research Simulation Notice:</strong> Synthetic multi-regime datasets and simulated returns are strictly for quantitative research and do not represent live trading performance. Next-bar open execution, commission/slippage, and causal splits enforced.
      </div>

      <nav className="tabs">
        {(
          [
            ['backtest', 'Backtest & Walk-Forward', BarChart3],
            ['statarb', 'Statistical Arbitrage', GitCompare],
            ['regimes', 'ML Market Regimes', Activity],
            ['portfolio', 'Portfolio Optimization', PieChart],
            ['montecarlo', 'Monte Carlo Stress', Layers],
            ['paper', 'Paper Trading Desk', CandlestickChart],
          ] as const
        ).map(([k, label, Icon]) => (
          <button key={k} className={`tab-btn ${tab === k ? 'active' : ''}`} onClick={() => setTab(k)}>
            <Icon size={14} /> {label}
          </button>
        ))}
      </nav>

      {error && <div className="card" style={{ borderColor: 'var(--red)', marginBottom: 14 }}>{error}</div>}

      {tab === 'backtest' && bt && (
        <>
          <div className="kpi-grid">
            <div className="card">
              <div className="kpi-label">Total Return vs Benchmark</div>
              <div className="kpi-val">{bt.metrics.total_return_pct}%</div>
              <div className="kpi-sub">Benchmark: {bt.metrics.benchmark_return_pct}% · Excess: {bt.metrics.excess_return_pct}%</div>
            </div>
            <div className="card">
              <div className="kpi-label">Sharpe / Sortino</div>
              <div className="kpi-val">{bt.metrics.sharpe_ratio} / {bt.metrics.sortino_ratio}</div>
              <div className="kpi-sub">Calmar: {bt.metrics.calmar_ratio} · Bench Sharpe: {bt.metrics.benchmark_sharpe}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Max Drawdown</div>
              <div className="kpi-val">-{bt.metrics.max_drawdown_pct}%</div>
              <div className="kpi-sub">Win Rate: {bt.metrics.win_rate_pct}% · PF: {bt.metrics.profit_factor}</div>
            </div>
            <div className="card">
              <div className="kpi-label">Trades &amp; Friction Paid</div>
              <div className="kpi-val">${bt.metrics.total_friction_usd.toLocaleString()}</div>
              <div className="kpi-sub">{bt.metrics.total_trades} closed trades · Next-bar causal fills</div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="section-title">
                <span>Equity Curve (Green) vs Equal-Weight Benchmark (Blue Dashed)</span>
              </div>
              <PolylineChart
                seriesA={bt.equity_curve.map((p) => p.equity)}
                seriesB={bt.equity_curve.map((p) => p.benchmark)}
              />
            </div>

            <div className="card">
              <div className="section-title">Walk-Forward Out-of-Sample Validation</div>
              {wf && (
                <table>
                  <thead>
                    <tr>
                      <th>Fold</th>
                      <th>Test Window</th>
                      <th>IS Sharpe</th>
                      <th>OOS Sharpe</th>
                      <th>OOS Ret</th>
                    </tr>
                  </thead>
                  <tbody>
                    {wf.folds.map((f) => (
                      <tr key={f.fold}>
                        <td className="mono">{f.fold}</td>
                        <td className="mono" style={{ fontSize: 11 }}>{f.test_range}</td>
                        <td className="mono">{f.in_sample_sharpe}</td>
                        <td className="mono">{f.oos_sharpe}</td>
                        <td className="mono">{f.oos_return_pct}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </>
      )}

      {tab === 'statarb' && statArb && (
        <div className="grid-2">
          <div className="card">
            <div className="section-title">
              <span>Pair Cointegration &amp; Mean-Reversion Metrics ({statArb.pair})</span>
              <span className={`badge ${statArb.cointegrated_signal ? 'ok' : 'warn'}`}>
                {statArb.cointegrated_signal ? 'STATIONARY SPREAD' : 'WEAK STATIONARITY'}
              </span>
            </div>
            <div className="kpi-grid">
              <div className="card">
                <div className="kpi-label">OLS Hedge Ratio (Beta)</div>
                <div className="kpi-val">{statArb.hedge_ratio_beta}</div>
              </div>
              <div className="card">
                <div className="kpi-label">OU Half-Life</div>
                <div className="kpi-val">{statArb.half_life_bars} bars</div>
              </div>
              <div className="card">
                <div className="kpi-label">ADF AR(1) t-Stat</div>
                <div className="kpi-val">{statArb.adf_ar1_t_stat}</div>
              </div>
            </div>
          </div>
          <div className="card">
            <div className="section-title">Spread Z-Score Trajectory</div>
            <PolylineChart seriesA={statArb.series.map((s) => s.zscore)} colorA="#38bdf8" />
          </div>
        </div>
      )}

      {tab === 'regimes' && regimes && (
        <div className="card">
          <div className="section-title">
            <span>Causal GaussianMixture Regime Classifier ({regimes.symbol})</span>
            <span className="badge ok">
              Zero Leakage: Fit on {regimes.train_bars} bars, OOS {regimes.out_of_sample_bars} bars
            </span>
          </div>
          <div className="row" style={{ marginBottom: 12 }}>
            {Object.entries(regimes.cluster_volatility_ann).map(([k, v]) => (
              <span key={k} className="badge info mono">{k}: {v}% ann. vol</span>
            ))}
          </div>
          <PolylineChart seriesA={regimes.timeline.map((t) => t.close)} />
        </div>
      )}

      {tab === 'portfolio' && portOpt && (
        <div className="card">
          <div className="section-title">
            <span>Shrinkage Covariance Portfolio Optimizer (Out-of-Sample Sharpe: {portOpt.oos_sharpe} vs EW {portOpt.equal_weight_oos_sharpe})</span>
            <select value={optMethod} onChange={(e) => setOptMethod(e.target.value)}>
              <option value="max_sharpe">Max Sharpe (Tangency)</option>
              <option value="min_variance">Minimum Variance</option>
              <option value="risk_parity">Equal Risk Contribution (Risk Parity)</option>
            </select>
          </div>
          <table>
            <thead>
              <tr>
                <th>Asset</th>
                <th>Target Weight</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(portOpt.weights).map(([sym, w]) => (
                <tr key={sym}>
                  <td className="mono">{sym}</td>
                  <td className="mono">{w}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === 'montecarlo' && mc && (
        <div className="grid-2">
          <div className="card">
            <div className="section-title">Block-Bootstrap Monte Carlo ({mc.simulations} paths · {mc.horizon_days}d)</div>
            <div className="kpi-grid">
              <div className="card">
                <div className="kpi-label">Median Terminal Wealth</div>
                <div className="kpi-val">${mc.median_terminal_usd.toLocaleString()}</div>
              </div>
              <div className="card">
                <div className="kpi-label">95% VaR / CVaR</div>
                <div className="kpi-val">{mc.var_95_pct}% / {mc.cvar_95_pct}%</div>
              </div>
              <div className="card">
                <div className="kpi-label">Prob(Profit)</div>
                <div className="kpi-val">{mc.prob_profit_pct}%</div>
              </div>
            </div>
          </div>
          <div className="card">
            <div className="section-title">P50 Median (Green) vs P95 Upper Band (Blue)</div>
            <PolylineChart seriesA={mc.fan_curve.map((x) => x.p50)} seriesB={mc.fan_curve.map((x) => x.p95)} />
          </div>
        </div>
      )}

      {tab === 'paper' && paper && (
        <div className="grid-2">
          <div className="card">
            <div className="section-title">
              <span>Simulated Paper Trading Desk ({paper.current_date})</span>
              <button className="btn" onClick={() => void api.paperStep().then(setPaper)}>
                Advance +5 Bars
              </button>
            </div>
            <div className="row" style={{ marginBottom: 12 }}>
              <select value={paperSym} onChange={(e) => setPaperSym(e.target.value)}>
                {Object.keys(paper.quotes).map((q) => (
                  <option key={q} value={q}>
                    {q} (${paper.quotes[q]})
                  </option>
                ))}
              </select>
              <input type="number" value={paperQty} onChange={(e) => setPaperQty(Number(e.target.value))} style={{ width: 90 }} />
              <button className="btn primary" onClick={() => void api.paperOrder(paperSym, 'buy', paperQty).then(setPaper)}>
                Buy
              </button>
              <button className="btn" onClick={() => void api.paperOrder(paperSym, 'sell', paperQty).then(setPaper)}>
                Sell
              </button>
            </div>
            <div className="mono" style={{ fontSize: 13 }}>
              Equity: <strong>${paper.total_equity_usd.toLocaleString()}</strong> · Cash: ${paper.cash_usd.toLocaleString()} · PnL: ${paper.total_pnl_usd.toLocaleString()}
            </div>
          </div>
          <div className="card">
            <div className="section-title">Open Positions</div>
            {paper.positions.length === 0 ? (
              <div style={{ color: 'var(--muted)', fontSize: 13 }}>No open positions. Submit a paper order on the left.</div>
            ) : (
              <table>
                <thead>
                  <tr><th>Symbol</th><th>Qty</th><th>Avg Cost</th><th>Mkt Price</th><th>Unrealized PnL</th></tr>
                </thead>
                <tbody>
                  {paper.positions.map((p) => (
                    <tr key={p.symbol}>
                      <td className="mono">{p.symbol}</td>
                      <td className="mono">{p.quantity}</td>
                      <td className="mono">${p.avg_cost}</td>
                      <td className="mono">${p.market_price}</td>
                      <td className="mono">${p.unrealized_pnl}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

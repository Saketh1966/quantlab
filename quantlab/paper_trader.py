"""Simulated Paper Trading Ledger advancing through historical or synthetic market ticks."""

from __future__ import annotations

import time
from typing import Any

from quantlab.data import AssetUniverseEntry
from quantlab.models import PaperOrderRequest


class PaperTradingDesk:
    """Maintains cash, positions, order blotter, and tick progression for paper trading."""

    def __init__(self, universe: dict[str, AssetUniverseEntry], initial_cash: float = 100_000.0) -> None:
        self.universe = universe
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.tick_index = 250
        self.positions: dict[str, float] = {}
        self.avg_cost: dict[str, float] = {}
        self.orders: list[dict[str, Any]] = []

    def current_price(self, symbol: str) -> float:
        ent = self.universe[symbol]
        idx = min(self.tick_index, len(ent.df) - 1)
        return float(ent.df["close"].iloc[idx])

    def current_date(self) -> str:
        df = next(iter(self.universe.values())).df
        idx = min(self.tick_index, len(df) - 1)
        return str(df["date"].iloc[idx])

    def submit_order(self, req: PaperOrderRequest) -> dict[str, Any]:
        sym = req.symbol.upper()
        if sym not in self.universe:
            raise ValueError(f"Unknown symbol '{sym}'")
        px = self.current_price(sym)
        notional = px * req.quantity
        commission = notional * 0.0005

        if req.side == "buy":
            if self.cash < notional + commission:
                raise ValueError(f"Insufficient buying power: need ${notional + commission:.2f}, have ${self.cash:.2f}")
            prev_q = self.positions.get(sym, 0.0)
            new_q = prev_q + req.quantity
            self.avg_cost[sym] = (prev_q * self.avg_cost.get(sym, 0.0) + notional) / new_q
            self.positions[sym] = new_q
            self.cash -= notional + commission
        else:
            prev_q = self.positions.get(sym, 0.0)
            if prev_q < req.quantity:
                raise ValueError(f"Insufficient shares of {sym}: hold {prev_q:.4f}, tried to sell {req.quantity}")
            self.positions[sym] = prev_q - req.quantity
            if self.positions[sym] < 1e-8:
                self.positions.pop(sym, None)
                self.avg_cost.pop(sym, None)
            self.cash += notional - commission

        rec = {
            "timestamp": time.time(),
            "date": self.current_date(),
            "symbol": sym,
            "side": req.side.upper(),
            "quantity": req.quantity,
            "fill_price": round(px, 4),
            "commission_usd": round(commission, 2),
        }
        self.orders.insert(0, rec)
        return self.snapshot()

    def advance_ticks(self, bars: int = 5) -> dict[str, Any]:
        max_len = min(len(e.df) for e in self.universe.values())
        self.tick_index = min(max_len - 1, self.tick_index + max(1, bars))
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        pos_list = []
        equity = self.cash
        for sym, qty in sorted(self.positions.items()):
            px = self.current_price(sym)
            mv = qty * px
            cost = self.avg_cost.get(sym, px)
            equity += mv
            pos_list.append(
                {
                    "symbol": sym,
                    "quantity": round(qty, 4),
                    "avg_cost": round(cost, 4),
                    "market_price": round(px, 4),
                    "market_value": round(mv, 2),
                    "unrealized_pnl": round((px - cost) * qty, 2),
                }
            )
        quotes = {
            sym: round(self.current_price(sym), 2)
            for sym in sorted(self.universe.keys())
            if sym != "SYN_DELIST"
        }
        return {
            "is_simulated": True,
            "current_date": self.current_date(),
            "tick_index": self.tick_index,
            "cash_usd": round(self.cash, 2),
            "total_equity_usd": round(equity, 2),
            "total_pnl_usd": round(equity - self.initial_cash, 2),
            "positions": pos_list,
            "quotes": quotes,
            "recent_orders": self.orders[:20],
        }

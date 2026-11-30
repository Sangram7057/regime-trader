"""Position tracker: live fills, P&L accounting, and PortfolioState sync.

Subscribes to the broker's fill stream (WebSocket) and updates internal state on
every fill: per-position bookkeeping, realized/unrealized P&L, and the shared
:class:`~core.risk_manager.CircuitBreaker`. It also builds the
:class:`~core.risk_manager.PortfolioState` the risk manager consumes, and can
reconcile tracked vs. actual positions on startup.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import pandas as pd

from core.risk_manager import CircuitBreaker, PortfolioState
from core.risk_manager import Position as RiskPosition
from core.risk_manager import CONTRACT_SIZES, DEFAULT_FX_CONTRACT
from core.regime_strategies import Direction

from .metaquotes_client import BrokerClient

logger = logging.getLogger("regime_trader.positions")


@dataclass
class TrackedPosition:
    """Per-position tracking record."""

    symbol: str
    side: str                        # "LONG" / "SHORT"
    volume: float                    # lots
    entry_price: float
    current_price: float
    stop_loss: Optional[float]
    entry_time: pd.Timestamp
    unrealized_pnl: float = 0.0
    regime_at_entry: Optional[str] = None
    regime_current: Optional[str] = None
    ann_vol: Optional[float] = None
    sector: Optional[str] = None
    ticket: Optional[str] = None

    def holding_period(self, now: Optional[pd.Timestamp] = None) -> pd.Timedelta:
        """Time the position has been open (handles tz-naive entry times)."""
        now = now or pd.Timestamp.now(tz="UTC")
        entry = self.entry_time
        if entry is not None and entry.tzinfo is None:
            entry = entry.tz_localize("UTC")
        return now - entry

    def notional(self) -> float:
        """USD notional = volume * contract_size * current_price."""
        contract = CONTRACT_SIZES.get(self.symbol, DEFAULT_FX_CONTRACT)
        return self.volume * contract * self.current_price


class PositionTracker:
    """Tracks open positions, P&L, and feeds PortfolioState + CircuitBreaker."""

    def __init__(
        self,
        client: BrokerClient,
        circuit_breaker: Optional[CircuitBreaker] = None,
        on_fill: Optional[Callable[[dict], None]] = None,
    ) -> None:
        """Initialize with a connected broker client and (optional) circuit breaker."""
        self.client = client
        self.sdk = client.raw_sdk()
        self.circuit_breaker = circuit_breaker
        self.on_fill = on_fill

        self.positions: dict[str, TrackedPosition] = {}
        self.realized_pnl: float = 0.0
        self.peak_equity: float = 0.0
        self.daily_start_equity: float = 0.0
        self.weekly_start_equity: float = 0.0
        self.trades_today: int = 0
        self._subscription: Optional[Any] = None

    # ===================================================================== #
    # Startup reconciliation
    # ===================================================================== #
    def sync(self) -> None:
        """Reconcile tracked positions with the broker's actual positions."""
        actual = {p.symbol: p for p in self.client.get_positions()}
        # Drop tracked positions the broker no longer reports.
        for symbol in list(self.positions):
            if symbol not in actual:
                logger.warning("sync: dropping stale tracked position %s (not at broker)", symbol)
                self.positions.pop(symbol)
        # Add/refresh from the broker.
        for symbol, bp in actual.items():
            existing = self.positions.get(symbol)
            self.positions[symbol] = TrackedPosition(
                symbol=symbol,
                side=bp.side,
                volume=bp.volume,
                entry_price=bp.entry_price,
                current_price=bp.current_price,
                stop_loss=bp.stop_loss,
                entry_time=self._to_ts(bp.opened_at) if existing is None else existing.entry_time,
                unrealized_pnl=bp.unrealized_pnl,
                regime_at_entry=existing.regime_at_entry if existing else None,
                regime_current=existing.regime_current if existing else None,
                ann_vol=existing.ann_vol if existing else None,
                sector=existing.sector if existing else None,
                ticket=bp.ticket,
            )
        acct = self.client.get_account()
        self.peak_equity = max(self.peak_equity, acct.equity)
        if self.daily_start_equity == 0.0:
            self.daily_start_equity = acct.equity
        if self.weekly_start_equity == 0.0:
            self.weekly_start_equity = acct.equity
        logger.info("sync: %d open positions reconciled; equity=%.2f", len(self.positions), acct.equity)

    # ===================================================================== #
    # WebSocket subscription
    # ===================================================================== #
    def start(self) -> None:
        """Subscribe to the broker fill/trade stream for instant notifications."""
        if not hasattr(self.sdk, "subscribe"):
            logger.warning("SDK has no subscribe(); position updates will rely on sync().")
            return
        self._subscription = self.sdk.subscribe(["fills", "positions"], None, self.on_message)
        logger.info("Subscribed to fill/position stream.")

    def stop(self) -> None:
        """Unsubscribe from the stream."""
        try:
            if self._subscription is not None and hasattr(self._subscription, "close"):
                self._subscription.close()
        finally:
            self._subscription = None

    def on_message(self, message: dict) -> None:
        """Handle a raw stream message (fills, position updates)."""
        try:
            mtype = (message or {}).get("type", "")
            if mtype in ("fill", "trade", "execution"):
                self._handle_fill(message)
            elif mtype in ("position", "position_update"):
                self._handle_position_update(message)
        except Exception as exc:  # noqa: BLE001
            logger.error("on_message failed: %s (%s)", exc, message)

    # ===================================================================== #
    # Fill / update handling
    # ===================================================================== #
    def _handle_fill(self, fill: dict) -> None:
        """Update state on a fill and notify the circuit breaker."""
        symbol = fill.get("symbol")
        side = str(fill.get("side", "LONG")).upper()
        volume = float(fill.get("volume", fill.get("filled_volume", 0.0)))
        price = float(fill.get("price", fill.get("filled_price", 0.0)))
        realized = float(fill.get("realized_pnl", 0.0))
        closing = bool(fill.get("closing", False)) or realized != 0.0

        if closing:
            self.realized_pnl += realized
            self.trades_today += 1
            self.positions.pop(symbol, None)
            logger.info("Fill CLOSE %s realized=%.2f", symbol, realized)
        else:
            self.trades_today += 1
            self.positions[symbol] = TrackedPosition(
                symbol=symbol, side=side, volume=volume, entry_price=price, current_price=price,
                stop_loss=fill.get("stop_loss"), entry_time=self._to_ts(fill.get("time")),
                regime_at_entry=fill.get("regime"), regime_current=fill.get("regime"),
                ann_vol=fill.get("ann_vol"), sector=fill.get("sector"), ticket=fill.get("ticket"),
            )
            logger.info("Fill OPEN %s %s %.2f @ %.5f", symbol, side, volume, price)

        # Push updated equity/drawdown into the circuit breaker on every fill.
        if self.circuit_breaker is not None:
            acct = self.client.get_account()
            self.peak_equity = max(self.peak_equity, acct.equity)
            self.circuit_breaker.update(realized, acct.equity)
            self.circuit_breaker.check(self.get_portfolio_state())

        if self.on_fill is not None:
            self.on_fill(fill)

    def _handle_position_update(self, msg: dict) -> None:
        """Refresh mark price / unrealized P&L for an open position."""
        symbol = msg.get("symbol")
        pos = self.positions.get(symbol)
        if pos is None:
            return
        if "current_price" in msg or "price_current" in msg:
            pos.current_price = float(msg.get("current_price", msg.get("price_current")))
        if "unrealized_pnl" in msg or "profit" in msg:
            pos.unrealized_pnl = float(msg.get("unrealized_pnl", msg.get("profit")))
        if "regime" in msg:
            pos.regime_current = msg["regime"]

    # ===================================================================== #
    # Accessors
    # ===================================================================== #
    def get_position(self, symbol: str) -> Optional[TrackedPosition]:
        """Return the tracked position for a symbol, or None."""
        return self.positions.get(symbol)

    def open_positions(self) -> list[TrackedPosition]:
        """All currently tracked open positions."""
        return list(self.positions.values())

    def unrealized_pnl(self) -> float:
        """Aggregate unrealized P&L across tracked positions."""
        return sum(p.unrealized_pnl for p in self.positions.values())

    def total_exposure(self, equity: float) -> float:
        """Gross notional as a fraction of equity."""
        if equity <= 0:
            return 0.0
        return sum(p.notional() for p in self.positions.values()) / equity

    def update_regime(self, symbol: str, regime: str) -> None:
        """Update the current regime seen by an open position (entry vs current)."""
        pos = self.positions.get(symbol)
        if pos is not None:
            pos.regime_current = regime

    # ===================================================================== #
    # PortfolioState for the risk manager
    # ===================================================================== #
    def get_portfolio_state(self, flicker_rate: int = 0, regime_uncertain: bool = False) -> PortfolioState:
        """Build the :class:`PortfolioState` consumed by the risk manager."""
        acct = self.client.get_account()
        equity = acct.equity
        risk_positions = [
            RiskPosition(
                symbol=p.symbol,
                direction=Direction.LONG if p.side == "LONG" else Direction.SHORT,
                size_pct=(p.notional() / equity) if equity else 0.0,
                leverage=1.0,
                entry_price=p.entry_price,
                stop_loss=p.stop_loss or 0.0,
                ann_vol=p.ann_vol,
                sector=p.sector,
                opened_at=p.entry_time,
            )
            for p in self.positions.values()
        ]
        self.peak_equity = max(self.peak_equity, equity)
        return PortfolioState(
            equity=equity,
            cash=acct.balance,
            buying_power=acct.buying_power,
            positions=risk_positions,
            daily_pnl=equity - self.daily_start_equity,
            weekly_pnl=equity - self.weekly_start_equity,
            peak_equity=self.peak_equity,
            daily_start_equity=self.daily_start_equity or equity,
            weekly_start_equity=self.weekly_start_equity or equity,
            trades_today=self.trades_today,
            flicker_rate=flicker_rate,
            regime_uncertain=regime_uncertain,
            margin_level=acct.margin_level,
            timestamp=pd.Timestamp.now(tz="UTC"),
        )

    # ===================================================================== #
    # Daily / weekly rollover
    # ===================================================================== #
    def reset_daily(self) -> None:
        """Roll the daily baseline (call at the start of a trading day)."""
        self.daily_start_equity = self.client.get_account().equity
        self.trades_today = 0
        if self.circuit_breaker is not None:
            self.circuit_breaker.reset_daily()

    def reset_weekly(self) -> None:
        """Roll the weekly baseline (call at the start of a trading week)."""
        self.weekly_start_equity = self.client.get_account().equity
        if self.circuit_breaker is not None:
            self.circuit_breaker.reset_weekly()

    # ===================================================================== #
    # Helpers
    # ===================================================================== #
    @staticmethod
    def _to_ts(value: Any) -> pd.Timestamp:
        if value is None:
            return pd.Timestamp.now(tz="UTC")
        try:
            return pd.Timestamp(value)
        except Exception:  # noqa: BLE001
            return pd.Timestamp.now(tz="UTC")

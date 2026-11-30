"""Order executor: placement, brackets, modification, and cancellation.

Turns a validated (risk-approved) :class:`~core.regime_strategies.Signal` into
concrete MetaQuotes orders and manages their lifecycle:

    * :meth:`submit_order` — marketable LIMIT (±0.1% of price) by default, cancel
      after 30s if unfilled, optional retry at market.
    * :meth:`submit_bracket_order` — entry + stop + take-profit as an MT5 OCO.
    * :meth:`modify_stop` — tighten-only (never widen a stop).
    * :meth:`cancel_order` / :meth:`close_position` / :meth:`close_all_positions`.

Every order is tagged with a unique ``trade_id`` that links the originating
signal, the risk decision, the order, and the eventual fill.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from core.regime_strategies import Direction, Signal

from .metaquotes_client import BrokerClient

logger = logging.getLogger("regime_trader.orders")


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class OrderStatus(Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class OrderResult:
    """Outcome + lifecycle record of an order operation."""

    trade_id: str
    order_id: Optional[str]
    symbol: str
    side: OrderSide
    order_type: OrderType
    volume: float
    price: Optional[float]
    status: OrderStatus
    filled_price: Optional[float] = None
    filled_volume: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    message: Optional[str] = None
    signal: Optional[Signal] = None
    risk_decision: Optional[Any] = None
    created_at: Optional[float] = None


class OrderExecutor:
    """Places, brackets, modifies, and cancels orders via the broker client."""

    def __init__(
        self,
        client: BrokerClient,
        config: Optional[dict] = None,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Initialize with a connected broker client.

        Args:
            client: The broker client used for order routing.
            config: Optional executor config: ``limit_offset_pct`` (0.001),
                ``limit_timeout_s`` (30), ``poll_interval_s`` (1),
                ``retry_at_market`` (False).
            sleeper / clock: Injectable time functions (tests pass fakes).
        """
        self.client = client
        self.sdk = client.raw_sdk()
        cfg = config or {}
        self.limit_offset_pct = float(cfg.get("limit_offset_pct", 0.001))   # ±0.1%
        self.limit_timeout_s = float(cfg.get("limit_timeout_s", 30.0))
        self.poll_interval_s = float(cfg.get("poll_interval_s", 1.0))
        self.retry_at_market = bool(cfg.get("retry_at_market", False))
        self._sleep = sleeper
        self._now = clock
        # trade_id -> linkage {signal, risk_decision, order, fill}
        self._registry: dict[str, dict] = {}

    # ===================================================================== #
    # Submit
    # ===================================================================== #
    def submit_order(
        self, signal: Signal, risk_decision: Any = None, reference_price: Optional[float] = None,
    ) -> OrderResult:
        """Submit a marketable LIMIT order, cancel after timeout, optional market retry.

        Args:
            signal: The risk-approved signal (direction, size, entry hint).
            risk_decision: The :class:`RiskDecision` that approved it (for linkage).
            reference_price: Current price; falls back to ``signal.entry_price``.

        Returns:
            The final :class:`OrderResult`.
        """
        trade_id = self._new_trade_id()
        side = self._side(signal)
        price = float(reference_price if reference_price is not None else signal.entry_price)
        volume = self._volume(signal)
        limit_price = self._limit_price(side, price)

        self._registry[trade_id] = {"signal": signal, "risk_decision": risk_decision, "order": None, "fill": None}

        payload = {
            "trade_id": trade_id, "symbol": signal.symbol, "side": side.value,
            "type": OrderType.LIMIT.value, "volume": volume, "price": limit_price,
        }
        result = self._place(payload, trade_id, side, OrderType.LIMIT, volume, limit_price, signal, risk_decision)
        if result.status is OrderStatus.REJECTED:
            return result

        filled = self._await_fill(result)
        if filled.status is OrderStatus.FILLED:
            return filled

        # Timed out unfilled → cancel, optionally retry at market.
        self.cancel_order(filled.order_id)
        filled.status = OrderStatus.CANCELLED
        logger.info("Order %s unfilled after %.0fs; cancelled.", trade_id, self.limit_timeout_s)
        if self.retry_at_market:
            logger.info("Retrying %s at market.", trade_id)
            mkt_payload = {
                "trade_id": trade_id, "symbol": signal.symbol, "side": side.value,
                "type": OrderType.MARKET.value, "volume": volume,
            }
            mkt = self._place(mkt_payload, trade_id, side, OrderType.MARKET, volume, None, signal, risk_decision)
            if mkt.status is OrderStatus.REJECTED:
                return mkt
            return self._await_fill(mkt)
        return filled

    def submit_bracket_order(
        self, signal: Signal, risk_decision: Any = None, reference_price: Optional[float] = None,
    ) -> OrderResult:
        """Submit an entry + stop-loss + take-profit bracket (MT5 OCO).

        The stop is mandatory (the risk manager guarantees one); take-profit is
        optional. The three legs are linked so filling one cancels the siblings.
        """
        if signal.stop_loss is None:
            raise ValueError("bracket order requires a stop-loss on the signal")
        trade_id = self._new_trade_id()
        side = self._side(signal)
        price = float(reference_price if reference_price is not None else signal.entry_price)
        volume = self._volume(signal)
        limit_price = self._limit_price(side, price)

        self._registry[trade_id] = {"signal": signal, "risk_decision": risk_decision, "order": None, "fill": None}
        payload = {
            "trade_id": trade_id, "symbol": signal.symbol, "side": side.value,
            "type": OrderType.LIMIT.value, "volume": volume, "price": limit_price,
            "stop_loss": float(signal.stop_loss),
            "take_profit": float(signal.take_profit) if signal.take_profit is not None else None,
            "oco": True,
        }
        result = self._place(
            payload, trade_id, side, OrderType.LIMIT, volume, limit_price, signal, risk_decision,
            stop_loss=signal.stop_loss, take_profit=signal.take_profit,
        )
        if result.status is OrderStatus.REJECTED:
            return result
        return self._await_fill(result)

    # ===================================================================== #
    # Modify / cancel / close
    # ===================================================================== #
    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """Move a position's stop — **tighten only, never widen**.

        For a long, the stop may only move up; for a short, only down. A widening
        request is refused and logged.
        """
        position = self._find_position(symbol)
        if position is None:
            logger.warning("modify_stop: no open position for %s", symbol)
            return False
        current_stop = position.stop_loss
        if current_stop is not None:
            if position.side == "LONG" and new_stop < current_stop:
                logger.warning("modify_stop refused (widen): %s long stop %.5f -> %.5f", symbol, current_stop, new_stop)
                return False
            if position.side == "SHORT" and new_stop > current_stop:
                logger.warning("modify_stop refused (widen): %s short stop %.5f -> %.5f", symbol, current_stop, new_stop)
                return False
        self.client._call(lambda: self.sdk.modify_order({"symbol": symbol, "stop_loss": float(new_stop)}))
        logger.info("Tightened stop for %s -> %.5f", symbol, new_stop)
        return True

    def cancel_order(self, order_id: Optional[str]) -> bool:
        """Cancel a working order by id."""
        if order_id is None:
            return False
        try:
            self.client._call(lambda: self.sdk.cancel_order(order_id))
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("cancel_order(%s) failed: %s", order_id, exc)
            return False

    def close_position(self, symbol: str, volume: Optional[float] = None) -> bool:
        """Close all or part of an open position on a symbol."""
        try:
            self.client._call(lambda: self.sdk.close_position(symbol, volume))
            logger.info("Closed position %s (%s)", symbol, "full" if volume is None else volume)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("close_position(%s) failed: %s", symbol, exc)
            return False

    def close_all_positions(self) -> int:
        """Flatten every open position; return the count closed."""
        closed = 0
        for pos in self.client.get_positions():
            if self.close_position(pos.symbol):
                closed += 1
        logger.warning("close_all_positions: %d positions closed", closed)
        return closed

    # ===================================================================== #
    # Linkage
    # ===================================================================== #
    def get_linkage(self, trade_id: str) -> Optional[dict]:
        """Return the signal→risk_decision→order→fill record for a trade id."""
        return self._registry.get(trade_id)

    # ===================================================================== #
    # Internals
    # ===================================================================== #
    def _place(
        self, payload: dict, trade_id: str, side: OrderSide, otype: OrderType,
        volume: float, price: Optional[float], signal: Signal, risk_decision: Any,
        stop_loss: Optional[float] = None, take_profit: Optional[float] = None,
    ) -> OrderResult:
        try:
            raw = self.client._call(lambda: self.sdk.place_order(payload))
        except Exception as exc:  # noqa: BLE001
            logger.error("place_order failed for %s: %s", signal.symbol, exc)
            return OrderResult(trade_id, None, signal.symbol, side, otype, volume, price,
                               OrderStatus.REJECTED, message=str(exc), signal=signal, risk_decision=risk_decision)
        raw = raw or {}
        result = OrderResult(
            trade_id=trade_id,
            order_id=str(raw.get("order_id", raw.get("ticket", trade_id))),
            symbol=signal.symbol, side=side, order_type=otype, volume=volume, price=price,
            status=self._status(raw.get("status", "pending")),
            filled_price=raw.get("filled_price"), filled_volume=float(raw.get("filled_volume", 0.0)),
            stop_loss=stop_loss, take_profit=take_profit,
            message=raw.get("message"), signal=signal, risk_decision=risk_decision, created_at=self._now(),
        )
        self._registry[trade_id]["order"] = result
        return result

    def _await_fill(self, result: OrderResult) -> OrderResult:
        """Poll for a fill until timeout; update the registry on fill."""
        deadline = self._now() + self.limit_timeout_s
        while self._now() < deadline:
            if result.status is OrderStatus.FILLED:
                break
            raw = self.client._call(lambda: self.sdk.order_status(result.order_id)) if hasattr(self.sdk, "order_status") else {}
            raw = raw or {}
            status = self._status(raw.get("status", result.status.value))
            result.status = status
            if status is OrderStatus.FILLED:
                result.filled_price = raw.get("filled_price", result.price)
                result.filled_volume = float(raw.get("filled_volume", result.volume))
                self._registry[result.trade_id]["fill"] = {
                    "price": result.filled_price, "volume": result.filled_volume, "at": self._now(),
                }
                logger.info("Filled %s %s @ %s", result.symbol, result.side.value, result.filled_price)
                return result
            if status in (OrderStatus.CANCELLED, OrderStatus.REJECTED):
                return result
            self._sleep(self.poll_interval_s)
        return result

    def _limit_price(self, side: OrderSide, price: float) -> float:
        """Marketable limit: buy slightly above, sell slightly below (±offset)."""
        if side is OrderSide.BUY:
            return round(price * (1.0 + self.limit_offset_pct), 6)
        return round(price * (1.0 - self.limit_offset_pct), 6)

    @staticmethod
    def _side(signal: Signal) -> OrderSide:
        # Long-only system; FLAT should be routed to close_position, not submit.
        return OrderSide.BUY if signal.direction is Direction.LONG else OrderSide.SELL

    @staticmethod
    def _volume(signal: Signal) -> float:
        """Volume in lots — carried on the signal metadata by the sizer, else size%."""
        if signal.metadata and "volume_lots" in signal.metadata:
            return float(signal.metadata["volume_lots"])
        return float(signal.position_size_pct)

    def _find_position(self, symbol: str):
        for pos in self.client.get_positions():
            if pos.symbol == symbol:
                return pos
        return None

    @staticmethod
    def _new_trade_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def _status(raw_status: Any) -> OrderStatus:
        s = str(raw_status).lower()
        mapping = {
            "filled": OrderStatus.FILLED, "closed": OrderStatus.FILLED, "done": OrderStatus.FILLED,
            "partially_filled": OrderStatus.PARTIALLY_FILLED, "partial": OrderStatus.PARTIALLY_FILLED,
            "cancelled": OrderStatus.CANCELLED, "canceled": OrderStatus.CANCELLED,
            "rejected": OrderStatus.REJECTED, "error": OrderStatus.REJECTED,
        }
        return mapping.get(s, OrderStatus.PENDING)

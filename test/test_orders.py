"""Tests for the broker client, order executor, and position tracker.

Uses an injected fake SDK (no live broker) to cover connect/backoff, order
lifecycle (limit fill, timeout→cancel→market retry), tighten-only stops, the
trade_id linkage, and fill→circuit-breaker propagation.
"""

from __future__ import annotations

import pandas as pd
import pytest

from broker.metaquotes_client import BrokerClient, LiveConfirmationError
from broker.order_executor import OrderExecutor, OrderStatus
from broker.position_tracker import PositionTracker
from core.regime_strategies import Direction, Signal
from core.risk_manager import CircuitBreaker


class FakeSDK:
    """Minimal in-memory broker transport for tests."""

    def __init__(self):
        self.fail_next = 0
        self._acct = {"login": "demo1", "equity": 100000, "balance": 100000, "margin": 0,
                      "margin_free": 100000, "currency": "USD", "is_paper": True, "leverage": 100}
        self.orders = {}
        self._oid = 0
        self.positions_list = []
        self.fill_after = 1  # polls before a limit fills (99 = never)

    def login(self, u, p, s=None):
        if self.fail_next > 0:
            self.fail_next -= 1
            raise ConnectionError("transient network")
        return {"session": "ok"}

    def ping(self):
        return True

    def account(self):
        return dict(self._acct)

    def positions(self):
        return list(self.positions_list)

    def place_order(self, payload):
        self._oid += 1
        oid = str(self._oid)
        self.orders[oid] = {"polls": 0, "payload": payload}
        return {"order_id": oid, "status": "pending"}

    def order_status(self, oid):
        o = self.orders[oid]
        o["polls"] += 1
        if o["payload"].get("type") == "market":
            return {"status": "filled", "filled_price": 2001.0, "filled_volume": o["payload"]["volume"]}
        if o["payload"].get("type") == "limit" and o["polls"] >= self.fill_after and self.fill_after < 99:
            return {"status": "filled", "filled_price": o["payload"].get("price"), "filled_volume": o["payload"]["volume"]}
        return {"status": "pending"}

    def cancel_order(self, oid):
        return True

    def modify_order(self, payload):
        return True

    def close_position(self, symbol, volume=None):
        self.positions_list = [p for p in self.positions_list if p["symbol"] != symbol]
        return True

    def subscribe(self, ch, sy, handler):
        return type("Sub", (), {"close": lambda self: None})()


def _noop(*a, **k):
    return None


def _client(fake) -> BrokerClient:
    c = BrokerClient({"paper_trading": True}, {"username": "u", "password": "p"}, sdk=fake, sleeper=_noop)
    return c.connect()


def _sig(**kw) -> Signal:
    d = dict(symbol="XAUUSD", direction=Direction.LONG, confidence=0.9, entry_price=2000.0,
             stop_loss=1960.0, position_size_pct=0.10, leverage=1.0, regime_id=0, regime_name="BULL",
             regime_probability=0.9, timestamp=pd.Timestamp("2024-01-02"), reasoning="x",
             strategy_name="S", metadata={"volume_lots": 0.5})
    d.update(kw)
    return Signal(**d)


def test_connect_reconnects_with_backoff() -> None:
    fake = FakeSDK()
    fake.fail_next = 2
    c = _client(fake)
    assert c.is_connected() and c.get_account().equity == 100000


def test_live_requires_confirmation() -> None:
    c = BrokerClient({"paper_trading": False}, {"username": "u", "password": "p"}, sdk=FakeSDK(), sleeper=_noop)
    with pytest.raises(LiveConfirmationError):
        c.connect()


def test_limit_order_fills_and_links() -> None:
    fake = FakeSDK()
    fake.fill_after = 1
    clock, sleeper = _clock_and_sleeper()
    ex = OrderExecutor(_client(fake), {"limit_timeout_s": 5, "poll_interval_s": 1}, sleeper=sleeper, clock=clock)
    r = ex.submit_order(_sig(), risk_decision={"approved": True})
    assert r.status is OrderStatus.FILLED
    link = ex.get_linkage(r.trade_id)
    assert link["signal"] is not None and link["fill"] is not None


def test_limit_timeout_then_market_retry() -> None:
    fake = FakeSDK()
    fake.fill_after = 99  # never fills as a limit
    clock, sleeper = _clock_and_sleeper()
    ex = OrderExecutor(_client(fake), {"limit_timeout_s": 3, "poll_interval_s": 1, "retry_at_market": True},
                       sleeper=sleeper, clock=clock)
    r = ex.submit_order(_sig())
    assert r.status is OrderStatus.FILLED and r.filled_price == 2001.0


def test_modify_stop_tighten_only() -> None:
    fake = FakeSDK()
    fake.positions_list = [{"symbol": "XAUUSD", "side": "LONG", "volume": 0.5, "price_open": 2000,
                            "price_current": 2010, "sl": 1960, "profit": 5}]
    ex = OrderExecutor(_client(fake), sleeper=_noop)
    assert ex.modify_stop("XAUUSD", 1980) is True     # tighten allowed
    assert ex.modify_stop("XAUUSD", 1900) is False    # widen refused


def test_position_tracker_fill_updates_breaker(tmp_path) -> None:
    fake = FakeSDK()
    c = _client(fake)
    cb = CircuitBreaker({"daily_dd_halt": 0.03, "max_dd_from_peak": 0.10, "halt_lock_file": str(tmp_path / "pt.lock")})
    pt = PositionTracker(c, circuit_breaker=cb)
    pt.sync()
    pt.on_message({"type": "fill", "symbol": "XAGUSD", "side": "LONG", "volume": 1.0,
                   "price": 25.0, "stop_loss": 24.0, "regime": "BULL", "ann_vol": 0.18, "sector": "metals"})
    assert "XAGUSD" in pt.positions and pt.trades_today == 1
    fake._acct["equity"] = 96000
    pt.on_message({"type": "fill", "symbol": "XAGUSD", "closing": True, "realized_pnl": -4000})
    assert pt.realized_pnl == -4000 and len(cb.get_history()) >= 1


# --------------------------------------------------------------------------- #
# Helper: a fake clock + sleeper sharing state (sleeper advances the clock).
# --------------------------------------------------------------------------- #
def _clock_and_sleeper():
    state = {"t": 0.0}

    def clock():
        return state["t"]

    def sleeper(seconds):
        state["t"] += seconds

    return clock, sleeper

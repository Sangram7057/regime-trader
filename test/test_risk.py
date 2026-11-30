"""Tests for the independent risk manager and circuit breakers.

Covers mandatory stops, per-trade sizing caps, drawdown circuit breakers
(reduce/halt/shutdown + lock file), correlation checks, duplicate blocking,
and forced deleveraging — the risk manager's absolute veto.
"""

from __future__ import annotations

import pandas as pd
import pytest

from core.regime_strategies import Direction, Signal
from core.risk_manager import (
    CircuitBreaker,
    MarketConditions,
    Position,
    PortfolioState,
    RiskAction,
    RiskManager,
)

CFG = {
    "max_risk_per_trade": 0.01, "max_exposure": 0.80, "max_leverage": 1.25,
    "max_single_position": 0.15, "max_concurrent": 5, "max_daily_trades": 20,
    "daily_dd_reduce": 0.02, "daily_dd_halt": 0.03, "weekly_dd_reduce": 0.05,
    "weekly_dd_halt": 0.07, "max_dd_from_peak": 0.10, "min_position_usd": 100,
    "correlation_reduce": 0.70, "correlation_reject": 0.85, "vol_reference": 0.07,
    "duplicate_window_seconds": 60,
}


@pytest.fixture
def lock_path(tmp_path):
    return str(tmp_path / "halt.lock")


def _rm(lock_path) -> RiskManager:
    return RiskManager({**CFG, "halt_lock_file": lock_path})


def _sig(**kw) -> Signal:
    d = dict(symbol="XAUUSD", direction=Direction.LONG, confidence=0.9, entry_price=2000.0,
             stop_loss=1960.0, position_size_pct=0.10, leverage=1.25, regime_id=0, regime_name="BULL",
             regime_probability=0.9, timestamp=pd.Timestamp("2024-01-02 10:00"), reasoning="x",
             strategy_name="S", metadata={"max_position_size_pct": 0.15, "ann_vol": 0.18})
    d.update(kw)
    return Signal(**d)


def _state(**kw) -> PortfolioState:
    d = dict(equity=100000, cash=100000, buying_power=200000, positions=[], peak_equity=100000,
             daily_start_equity=100000, weekly_start_equity=100000, margin_level=10.0,
             current_regime="BULL", timestamp=pd.Timestamp("2024-01-02 10:00"))
    d.update(kw)
    return PortfolioState(**d)


def test_normal_approval(lock_path) -> None:
    dec = _rm(lock_path).validate_signal(_sig(), _state())
    assert dec.approved and dec.modified_signal is not None


def test_missing_stop_is_rejected(lock_path) -> None:
    dec = _rm(lock_path).validate_signal(_sig(stop_loss=2000.0), _state())
    assert not dec.approved and "stop" in dec.rejection_reason.lower()


def test_single_position_cap(lock_path) -> None:
    dec = _rm(lock_path).validate_signal(_sig(position_size_pct=0.50, leverage=1.0), _state())
    assert dec.modified_signal.position_size_pct <= 0.15 + 1e-9


def test_daily_drawdown_reduce(lock_path) -> None:
    dec = _rm(lock_path).validate_signal(_sig(), _state(equity=97500))  # -2.5% day
    assert dec.approved and dec.action is RiskAction.REDUCE
    assert dec.modified_signal.position_size_pct <= 0.15 * 0.5 + 1e-9


def test_daily_drawdown_halt_closes_all(lock_path) -> None:
    dec = _rm(lock_path).validate_signal(_sig(), _state(equity=96500))  # -3.5% day
    assert not dec.approved and dec.action is RiskAction.HALT and dec.close_all


def test_peak_drawdown_shutdown_writes_lock(lock_path) -> None:
    from pathlib import Path

    rm = _rm(lock_path)
    dec = rm.validate_signal(_sig(), _state(equity=89000, peak_equity=100000,
                                            daily_start_equity=89000, weekly_start_equity=89000))
    assert dec.action is RiskAction.SHUTDOWN and Path(lock_path).exists()
    # Lock persists -> subsequent validation is blocked until cleared.
    assert not rm.validate_signal(_sig(), _state()).approved
    rm.circuit_breaker.clear_halt()
    assert not Path(lock_path).exists()


def test_correlation_reject_and_reduce(lock_path) -> None:
    pos = [Position("NAS100", Direction.LONG, 0.10, 1.0, 15000, 14000, 0.20, "index")]
    reject = _rm(lock_path).validate_signal(_sig(), _state(positions=pos, correlations={("XAUUSD", "NAS100"): 0.90}))
    assert not reject.approved and "correlation" in reject.rejection_reason.lower()
    halve = _rm(lock_path).validate_signal(_sig(leverage=1.0), _state(positions=pos, correlations={("XAUUSD", "NAS100"): 0.75}))
    assert halve.approved and any("halved" in m for m in halve.modifications)


def test_duplicate_blocked(lock_path) -> None:
    st = _state(recent_orders=[("XAUUSD", Direction.LONG, pd.Timestamp("2024-01-02 09:59:30"))])
    assert not _rm(lock_path).validate_signal(_sig(), st).approved


def test_wide_spread_rejected(lock_path) -> None:
    st = _state(market={"XAUUSD": MarketConditions(spread_pct=0.01)})
    assert not _rm(lock_path).validate_signal(_sig(), st).approved


def test_uncertain_regime_forces_leverage_1(lock_path) -> None:
    dec = _rm(lock_path).validate_signal(_sig(leverage=1.25), _state(regime_uncertain=True))
    assert dec.modified_signal.leverage == 1.0


def test_daily_trade_limit(lock_path) -> None:
    assert not _rm(lock_path).validate_signal(_sig(), _state(trades_today=20)).approved


def test_circuit_breaker_reset(lock_path) -> None:
    cb = CircuitBreaker({**CFG, "halt_lock_file": lock_path})
    assert cb.check(_state(equity=96500)).halted            # daily halt latches
    assert cb.check(_state()).halted                        # still latched
    cb.reset_daily()
    assert not cb.check(_state()).halted                    # cleared next day

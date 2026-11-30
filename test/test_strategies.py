"""Tests for the vol-ranked allocation strategies and orchestrator.

Covers per-band allocation/leverage, the mid-vol trend rule, tighten stops,
long-only direction, uncertainty sizing, rebalance throttling, and the
vol-rank→strategy mapping being independent of return-sorted labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import RegimeInfo, RegimeState
from core.regime_strategies import (
    Direction,
    HighVolDefensiveStrategy,
    LowVolBullStrategy,
    MidVolCautiousStrategy,
    Signal,
    StrategyOrchestrator,
    LABEL_TO_STRATEGY,
)

STRAT_CFG = {
    "low_vol_allocation": 0.95, "mid_vol_allocation_trend": 0.95,
    "mid_vol_allocation_no_trend": 0.60, "high_vol_allocation": 0.60,
    "low_vol_leverage": 1.25, "rebalance_threshold": 0.10,
    "uncertainty_size_mult": 0.50, "min_confidence": 0.55,
}


def _bars(n: int = 120, trend_up: bool = True, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = 0.001 if trend_up else -0.001
    close = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.004, n)))
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
         "volume": rng.lognormal(10, 0.3, n)}, index=idx,
    )


def _regime(state_id: int = 0, label: str = "BULL", prob: float = 0.9) -> RegimeState:
    return RegimeState(label=label, state_id=state_id, probability=prob,
                       state_probabilities={label: prob}, timestamp=pd.Timestamp("2020-06-01"),
                       is_confirmed=True, consecutive_bars=10)


def test_low_vol_allocation_and_leverage() -> None:
    sig = LowVolBullStrategy(STRAT_CFG).generate_signals("XAUUSD", _bars(), _regime())
    assert sig.direction is Direction.LONG
    assert sig.position_size_pct == 0.95 and sig.leverage == 1.25


def test_mid_vol_trend_vs_no_trend() -> None:
    up = MidVolCautiousStrategy(STRAT_CFG).generate_signals("X", _bars(trend_up=True), _regime())
    down = MidVolCautiousStrategy(STRAT_CFG).generate_signals("X", _bars(trend_up=False), _regime())
    assert up.position_size_pct == 0.95 and up.leverage == 1.0
    assert down.position_size_pct == 0.60 and down.leverage == 1.0


def test_high_vol_defensive_is_long_and_reduced() -> None:
    sig = HighVolDefensiveStrategy(STRAT_CFG).generate_signals("X", _bars(), _regime(label="CRASH"))
    assert sig.direction is Direction.LONG  # never short
    assert sig.position_size_pct == 0.60 and sig.leverage == 1.0


def test_stops_widen_with_volatility_band() -> None:
    bars = _bars()
    low = LowVolBullStrategy(STRAT_CFG).generate_signals("X", bars, _regime())
    high = HighVolDefensiveStrategy(STRAT_CFG).generate_signals("X", bars, _regime())
    # High-vol stop (50EMA - 1.0 ATR) sits below the low-vol stop.
    assert high.stop_loss <= low.stop_loss


def _infos(vols: list[float]) -> dict[int, RegimeInfo]:
    """Build regime_infos where state i has expected_volatility vols[i]."""
    labels = ["BULL", "BEAR", "NEUTRAL", "EUPHORIA", "CRASH"]
    return {
        i: RegimeInfo(regime_id=i, regime_name=labels[i], expected_return=0.0,
                      expected_volatility=v, recommended_strategy_type="x",
                      max_leverage_allowed=1.25, max_position_size_pct=0.15, min_confidence_to_act=0.55)
        for i, v in enumerate(vols)
    }


def test_orchestrator_maps_by_vol_rank_not_label() -> None:
    # 'BULL' (state 0) is the MOST volatile -> must get the defensive strategy.
    infos = _infos([2.0, -1.0, 0.0, 1.0, -2.0])  # state 0 highest vol, state 4 lowest
    orch = StrategyOrchestrator(STRAT_CFG, infos)
    assert isinstance(orch.strategy_for(0), HighVolDefensiveStrategy)   # BULL label, high vol
    assert isinstance(orch.strategy_for(4), LowVolBullStrategy)         # CRASH label, low vol


def test_uncertainty_halves_size_and_delevers() -> None:
    infos = _infos([-2.0, -1.0, 0.0, 1.0, 2.0])
    orch = StrategyOrchestrator(STRAT_CFG, infos)
    normal = orch.generate_signals(["X"], {"X": _bars()}, _regime(0, "BULL"), is_flickering=False)
    uncertain = orch.generate_signals(["X"], {"X": _bars()}, _regime(0, "BULL"), is_flickering=True)
    assert uncertain[0].position_size_pct == pytest.approx(normal[0].position_size_pct * 0.5)
    assert uncertain[0].leverage == 1.0
    assert "UNCERTAINTY" in uncertain[0].reasoning


def test_rebalance_throttle() -> None:
    infos = _infos([-2.0, -1.0, 0.0, 1.0, 2.0])
    orch = StrategyOrchestrator(STRAT_CFG, infos)
    target = orch.generate_signals(["X"], {"X": _bars()}, _regime(0, "BULL"))[0].position_size_pct
    orch.set_current_allocation("X", target)  # already at target
    assert orch.generate_signals(["X"], {"X": _bars()}, _regime(0, "BULL")) == []
    orch.set_current_allocation("X", 0.30)     # >10% drift
    assert len(orch.generate_signals(["X"], {"X": _bars()}, _regime(0, "BULL"))) == 1


def test_label_to_strategy_covers_all_labels() -> None:
    for label in ("CRASH", "STRONG_BEAR", "BEAR", "WEAK_BEAR", "NEUTRAL",
                  "WEAK_BULL", "BULL", "STRONG_BULL", "EUPHORIA"):
        assert label in LABEL_TO_STRATEGY


def test_insufficient_bars_returns_none() -> None:
    assert LowVolBullStrategy(STRAT_CFG).generate_signals("X", _bars(10), _regime()) is None

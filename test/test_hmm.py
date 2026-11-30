"""Tests for the HMM regime detection engine.

Covers BIC model selection, return-sorted labelling, vol-independent metadata,
filtered (causal) inference, and stability / flicker filtering.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import REGIME_LABELS, HMMEngine, RegimeState
from data.feature_engineering import build_features


def _synthetic_ohlcv(n: int = 1200, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vols = np.where((np.arange(n) // 120) % 2 == 0, 0.005, 0.025)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, vols)))
    high = close * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.003, n)))
    idx = pd.date_range("2018-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": rng.lognormal(10, 0.4, n)},
        index=idx,
    )


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return build_features(_synthetic_ohlcv(), dropna=True)


@pytest.fixture(scope="module")
def engine(features: pd.DataFrame) -> HMMEngine:
    cfg = {"n_candidates": [3, 4, 5], "n_init": 3, "min_train_bars": 200, "random_state": 1}
    return HMMEngine(cfg).fit(features)


def test_selects_a_candidate_by_lowest_bic(engine: HMMEngine) -> None:
    rep = engine.selection_report
    assert rep is not None
    assert rep.selected_n in (3, 4, 5)
    # The selected candidate must have the minimum BIC among those scored.
    assert rep.bic_scores[rep.selected_n] == min(rep.bic_scores.values())


def test_labels_are_return_sorted(engine: HMMEngine) -> None:
    n = engine.n_regimes
    expected = set(REGIME_LABELS[n])
    assert set(engine.labels.values()) == expected
    # Ascending mean return -> label order matches REGIME_LABELS.
    order = np.argsort(engine.model.means_[:, engine._return_idx])
    assert [engine.labels[int(s)] for s in order] == REGIME_LABELS[n]


def test_regime_info_metadata_present(engine: HMMEngine) -> None:
    for sid, info in engine.regime_info.items():
        assert info.max_leverage_allowed <= 1.25 + 1e-9
        assert 0.0 < info.max_position_size_pct <= 0.15
        assert info.recommended_strategy_type in {"trend_following", "balanced", "defensive", "risk_off"}


def test_filtered_prediction_is_causal(engine: HMMEngine, features: pd.DataFrame) -> None:
    X = features.to_numpy(dtype=float)
    short = engine.predict_regime_filtered(X[:400])
    long = engine.predict_regime_filtered(X[:500])
    assert short[399] == long[399]  # appending future bars must not change bar 399


def test_proba_rows_sum_to_one(engine: HMMEngine, features: pd.DataFrame) -> None:
    proba = engine.predict_regime_proba(features.to_numpy(dtype=float)[:200])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-9, atol=1e-9)


def test_stability_filter_confirms_after_persistence() -> None:
    eng = HMMEngine({"stability_bars": 3, "flicker_window": 20, "flicker_threshold": 4})
    eng.labels = {0: "A", 1: "B"}
    eng._reset_stability_state()
    probs0 = np.array([1.0, 0.0])
    probs1 = np.array([0.0, 1.0])
    for _ in range(5):
        rs = eng.observe(0, probs0, None)
    assert rs.state_id == 0 and rs.consecutive_bars >= 3
    # Two bars of state 1 should NOT yet confirm (needs 3).
    eng.observe(1, probs1, None)
    rs = eng.observe(1, probs1, None)
    assert rs.state_id == 0 and not eng.detect_regime_change()
    # Third bar confirms the change.
    rs = eng.observe(1, probs1, None)
    assert rs.state_id == 1 and eng.detect_regime_change()


def test_flicker_detection() -> None:
    eng = HMMEngine({"stability_bars": 1, "flicker_window": 20, "flicker_threshold": 4})
    eng.labels = {0: "A", 1: "B"}
    eng._reset_stability_state()
    p = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    for i in range(12):  # alternate every bar with stability_bars=1 -> many switches
        eng.observe(i % 2, p[i % 2], None)
    assert eng.get_regime_flicker_rate() > 4
    assert eng.is_flickering()


def test_transition_matrix_shape(engine: HMMEngine) -> None:
    tm = engine.get_transition_matrix()
    assert tm.shape == (engine.n_regimes, engine.n_regimes)
    np.testing.assert_allclose(tm.sum(axis=1), 1.0, rtol=1e-6)

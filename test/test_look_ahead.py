"""Tests verifying the absence of look-ahead bias.

The single most important correctness property of this system: a regime label at
time ``T`` must be *identical* whether it was computed from ``data[0:T]`` or from
``data[0:T+k]``. If appending future bars changes a past classification, the
backtest is contaminated by look-ahead and its results are fiction.

These tests exercise the real :class:`~core.hmm_engine.HMMEngine` forward
(filtered) inference and the causal feature pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.hmm_engine import HMMEngine
from data.feature_engineering import build_features, rolling_zscore


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _synthetic_ohlcv(n: int = 1200, seed: int = 7) -> pd.DataFrame:
    """Generate a regime-switching synthetic OHLCV series for tests."""
    rng = np.random.default_rng(seed)
    # Alternating calm / turbulent volatility blocks with mild drift.
    vols = np.where((np.arange(n) // 100) % 2 == 0, 0.005, 0.02)
    rets = rng.normal(0.0002, vols)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.003, n)))
    open_ = close * (1 + rng.normal(0, 0.001, n))
    volume = rng.lognormal(10, 0.4, n)
    idx = pd.date_range("2018-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return build_features(_synthetic_ohlcv(), dropna=True)


@pytest.fixture(scope="module")
def fitted_engine(features: pd.DataFrame) -> HMMEngine:
    config = {"n_candidates": [3, 4], "n_init": 3, "min_train_bars": 200, "random_state": 1}
    return HMMEngine(config).fit(features)


# --------------------------------------------------------------------------- #
# Feature causality
# --------------------------------------------------------------------------- #
def test_features_are_causal() -> None:
    """Feature values at bar t must not change when future bars are appended."""
    ohlcv = _synthetic_ohlcv(600)
    full = build_features(ohlcv)
    t = 500
    prefix = build_features(ohlcv.iloc[: t + 1])
    a, b = full.iloc[t], prefix.iloc[t]
    mask = a.notna() & b.notna()
    assert mask.any()
    np.testing.assert_allclose(a[mask].to_numpy(), b[mask].to_numpy(), rtol=1e-9, atol=1e-12)


def test_realized_vol_uses_only_past_bars() -> None:
    """Rolling z-score at t must depend only on bars <= t."""
    s = pd.Series(np.random.default_rng(0).normal(size=400))
    full = rolling_zscore(s, 100)
    prefix = rolling_zscore(s.iloc[:300], 100)
    np.testing.assert_allclose(full.iloc[299], prefix.iloc[299], rtol=1e-12)


# --------------------------------------------------------------------------- #
# Regime inference causality — the mandatory test
# --------------------------------------------------------------------------- #
def test_no_look_ahead_bias(fitted_engine: HMMEngine, features: pd.DataFrame) -> None:
    """Regime at T must be identical with data[0:T] vs data[0:T+k]."""
    X = features.to_numpy(dtype=float)
    t = 400

    regime_short = fitted_engine.predict_regime_filtered(X[: t + 1])[-1]  # index t from short
    regime_long = fitted_engine.predict_regime_filtered(X[: t + 101])[t]  # same index t from long

    assert regime_short == regime_long, "LOOK-AHEAD BIAS DETECTED"


def test_filtered_matches_incremental_step(fitted_engine: HMMEngine, features: pd.DataFrame) -> None:
    """Batch forward filter and the cached one-step filter must agree."""
    X = features.to_numpy(dtype=float)[:300]
    batch = fitted_engine.predict_regime_proba(X)

    fitted_engine.reset_live_filter()
    incremental = np.vstack([fitted_engine.filtered_step(row) for row in X])

    np.testing.assert_allclose(batch, incremental, rtol=1e-9, atol=1e-12)


def test_filtered_prefix_is_stable_across_lengths(fitted_engine: HMMEngine, features: pd.DataFrame) -> None:
    """Every bar of the filtered distribution is invariant to appended future bars."""
    X = features.to_numpy(dtype=float)
    short = fitted_engine.predict_regime_proba(X[:350])
    long = fitted_engine.predict_regime_proba(X[:500])
    np.testing.assert_allclose(short, long[:350], rtol=1e-9, atol=1e-12)


# --------------------------------------------------------------------------- #
# Walk-forward fold integrity (backtester still a stub — smoke checks only)
# --------------------------------------------------------------------------- #
def test_walkforward_folds_do_not_overlap_future() -> None:
    """Each fold's test window must start strictly after its train window."""
    pytest.importorskip("backtest.backtester")
    # Placeholder until Backtester.make_folds is implemented.
    pytest.skip("Backtester not yet implemented")


def test_signals_only_use_data_up_to_current_bar() -> None:
    """Signal generation at bar t must not reference bars > t."""
    pytest.skip("SignalGenerator not yet implemented")

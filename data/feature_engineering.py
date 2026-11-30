"""Feature engineering: technical indicators and feature computation.

Builds the observable feature matrix consumed by the HMM volatility classifier
from raw OHLCV data. Every feature is computed with **strictly causal** (trailing)
windows so a value at bar ``t`` never depends on any bar ``> t`` — this is what
keeps the downstream forward-algorithm inference free of look-ahead bias.

The public surface is a set of pure functions (each takes Series/DataFrame in and
returns a Series/DataFrame out, no hidden state) plus a thin :class:`FeatureEngineer`
wrapper for callers that prefer an object.

Feature groups (see :func:`build_features`):
    - Returns      : log returns over 1, 5, 20 periods
    - Volatility   : 20-period realized vol, 5/20 vol ratio
    - Volume       : 50-period z-scored volume, slope of 10-period volume SMA
    - Trend        : 14-period ADX, slope of 50-period price SMA
    - Mean revert  : RSI(14) z-score, distance from 200-SMA (% of price)
    - Momentum     : ROC over 10 and 20 periods
    - Range        : normalized ATR (14-period ATR / close)

All features are finally standardized with rolling 252-period z-scores.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

__all__ = [
    "log_returns",
    "realized_volatility",
    "vol_ratio",
    "normalized_volume",
    "volume_trend",
    "true_range",
    "adx",
    "rolling_slope",
    "sma_slope",
    "rsi",
    "rsi_zscore",
    "distance_from_sma",
    "roc",
    "normalized_atr",
    "rolling_zscore",
    "build_features",
    "FeatureEngineer",
]


# --------------------------------------------------------------------------- #
# Returns & volatility
# --------------------------------------------------------------------------- #
def log_returns(close: pd.Series, period: int = 1) -> pd.Series:
    """Log return over ``period`` bars: ``ln(close_t / close_{t-period})``."""
    return np.log(close / close.shift(period))


def realized_volatility(returns: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standard deviation of returns over ``window`` bars (causal)."""
    return returns.rolling(window).std()


def vol_ratio(returns: pd.Series, short: int = 5, long: int = 20) -> pd.Series:
    """Ratio of short-window to long-window realized volatility.

    Values ``> 1`` mean volatility is expanding (recent > baseline).
    """
    short_vol = returns.rolling(short).std()
    long_vol = returns.rolling(long).std()
    return short_vol / long_vol


# --------------------------------------------------------------------------- #
# Volume
# --------------------------------------------------------------------------- #
def normalized_volume(volume: pd.Series, window: int = 50) -> pd.Series:
    """Z-score of volume vs its trailing ``window``-bar mean/std."""
    mean = volume.rolling(window).mean()
    std = volume.rolling(window).std()
    return (volume - mean) / std


def volume_trend(
    volume: pd.Series, sma_window: int = 10, slope_window: int = 10
) -> pd.Series:
    """Slope of the ``sma_window``-period volume SMA over ``slope_window`` bars."""
    sma = volume.rolling(sma_window).mean()
    return rolling_slope(sma, slope_window)


# --------------------------------------------------------------------------- #
# Trend
# --------------------------------------------------------------------------- #
def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Wilder's True Range: max of H-L, |H-prev_close|, |L-prev_close|."""
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    )
    return ranges.max(axis=1)


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Average Directional Index (Wilder), a trend-strength measure in [0, 100].

    Uses Wilder's smoothing (``ewm`` with ``alpha = 1/period``), which is causal.
    Higher values indicate a stronger directional trend (either sign).
    """
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )

    alpha = 1.0 / period
    atr = true_range(high, low, close).ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    return dx.ewm(alpha=alpha, adjust=False).mean()


def rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """Ordinary-least-squares slope of ``series`` over a trailing ``window``.

    Fits ``y = a + b*x`` with ``x = 0..window-1`` on each trailing window and
    returns ``b``. Implemented in closed form for speed (constant x-grid).
    """
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    denom = np.sum(x_centered ** 2)

    def _slope(y: np.ndarray) -> float:
        return float(np.dot(x_centered, y - y.mean()) / denom)

    return series.rolling(window).apply(_slope, raw=True)


def sma_slope(close: pd.Series, window: int = 50, slope_window: Optional[int] = None) -> pd.Series:
    """Slope of the ``window``-period price SMA.

    ``slope_window`` defaults to ``window`` (slope measured over one SMA length).
    """
    sma = close.rolling(window).mean()
    return rolling_slope(sma, slope_window or window)


# --------------------------------------------------------------------------- #
# Mean reversion
# --------------------------------------------------------------------------- #
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index in [0, 100] (causal EWM smoothing)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - 100.0 / (1.0 + rs)
    # When avg_loss == 0 (pure gains) RSI is 100 by definition.
    return result.where(avg_loss != 0.0, 100.0)


def rsi_zscore(close: pd.Series, period: int = 14, window: int = 252) -> pd.Series:
    """Rolling z-score of RSI(``period``) over ``window`` bars."""
    return rolling_zscore(rsi(close, period), window)


def distance_from_sma(close: pd.Series, window: int = 200) -> pd.Series:
    """Distance of price from its ``window``-period SMA, as a fraction of price."""
    sma = close.rolling(window).mean()
    return (close - sma) / close


# --------------------------------------------------------------------------- #
# Momentum & range
# --------------------------------------------------------------------------- #
def roc(close: pd.Series, period: int) -> pd.Series:
    """Rate of Change (%) over ``period`` bars."""
    return (close / close.shift(period) - 1.0) * 100.0


def normalized_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """ATR(``period``) expressed as a fraction of close (Wilder smoothing)."""
    atr = true_range(high, low, close).ewm(alpha=1.0 / period, adjust=False).mean()
    return atr / close


# --------------------------------------------------------------------------- #
# Standardization
# --------------------------------------------------------------------------- #
def rolling_zscore(series: pd.Series, window: int = 252) -> pd.Series:
    """Standardize ``series`` with a trailing ``window``-bar mean and std.

    Strictly causal: the statistics at bar ``t`` use only bars ``<= t``.
    """
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std


# --------------------------------------------------------------------------- #
# Feature matrix assembly
# --------------------------------------------------------------------------- #
def _get_col(ohlcv: pd.DataFrame, name: str) -> pd.Series:
    """Fetch a column case-insensitively (``Close``/``close``/``CLOSE``)."""
    lower = {c.lower(): c for c in ohlcv.columns}
    if name in lower:
        return ohlcv[lower[name]].astype(float)
    raise KeyError(f"OHLCV frame is missing a '{name}' column (have {list(ohlcv.columns)})")


def build_features(
    ohlcv: pd.DataFrame,
    standardize: bool = True,
    zscore_window: int = 252,
    dropna: bool = False,
) -> pd.DataFrame:
    """Build the full HMM feature matrix from OHLCV data.

    Args:
        ohlcv: Frame with (case-insensitive) ``open``, ``high``, ``low``,
            ``close``, ``volume`` columns, indexed by timestamp.
        standardize: If True, apply a rolling ``zscore_window`` z-score to every
            feature column (recommended for the Gaussian HMM).
        zscore_window: Lookback for the standardization z-score.
        dropna: If True, drop leading rows containing NaNs (from indicator
            warm-up). Callers running walk-forward usually keep the index intact
            and drop later, so this defaults to False.

    Returns:
        Feature matrix aligned to ``ohlcv.index``. Column order is stable.
    """
    high = _get_col(ohlcv, "high")
    low = _get_col(ohlcv, "low")
    close = _get_col(ohlcv, "close")
    volume = _get_col(ohlcv, "volume")

    r1 = log_returns(close, 1)

    features = pd.DataFrame(index=ohlcv.index)

    # Returns
    features["ret_1"] = r1
    features["ret_5"] = log_returns(close, 5)
    features["ret_20"] = log_returns(close, 20)

    # Volatility
    features["rvol_20"] = realized_volatility(r1, 20)
    features["vol_ratio_5_20"] = vol_ratio(r1, 5, 20)

    # Volume
    features["volume_z_50"] = normalized_volume(volume, 50)
    features["volume_trend_10"] = volume_trend(volume, 10, 10)

    # Trend
    features["adx_14"] = adx(high, low, close, 14)
    features["sma_slope_50"] = sma_slope(close, 50)

    # Mean reversion
    features["rsi_z"] = rsi_zscore(close, 14, zscore_window)
    features["dist_sma_200"] = distance_from_sma(close, 200)

    # Momentum
    features["roc_10"] = roc(close, 10)
    features["roc_20"] = roc(close, 20)

    # Range
    features["atr_norm_14"] = normalized_atr(high, low, close, 14)

    # Kill any infinities from divisions before standardizing.
    features = features.replace([np.inf, -np.inf], np.nan)

    if standardize:
        features = features.apply(lambda col: rolling_zscore(col, zscore_window))
        features = features.replace([np.inf, -np.inf], np.nan)

    if dropna:
        features = features.dropna()

    return features


class FeatureEngineer:
    """Object wrapper around the pure feature functions.

    Holds configuration (indicator/standardization windows) and delegates to
    :func:`build_features`. Provided for callers that prefer an instance; the
    pure functions remain the canonical API.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        """Initialize with optional feature parameters.

        Args:
            config: Optional dict; recognized keys: ``zscore_window`` (default
                252), ``standardize`` (default True).
        """
        self.config = config or {}
        self.zscore_window: int = int(self.config.get("zscore_window", 252))
        self.standardize: bool = bool(self.config.get("standardize", True))

    def build(self, ohlcv: pd.DataFrame, dropna: bool = False) -> pd.DataFrame:
        """Build the full feature matrix (see :func:`build_features`)."""
        return build_features(
            ohlcv,
            standardize=self.standardize,
            zscore_window=self.zscore_window,
            dropna=dropna,
        )

    # Convenience passthroughs -------------------------------------------------
    def log_returns(self, close: pd.Series, period: int = 1) -> pd.Series:
        """See :func:`log_returns`."""
        return log_returns(close, period)

    def realized_volatility(self, returns: pd.Series, window: int = 20) -> pd.Series:
        """See :func:`realized_volatility`."""
        return realized_volatility(returns, window)

    def trend_strength(self, ohlcv: pd.DataFrame, period: int = 14) -> pd.Series:
        """ADX trend strength; see :func:`adx`."""
        return adx(_get_col(ohlcv, "high"), _get_col(ohlcv, "low"), _get_col(ohlcv, "close"), period)

    def momentum(self, close: pd.Series, window: int = 10) -> pd.Series:
        """Rate-of-change momentum; see :func:`roc`."""
        return roc(close, window)

    def validate_causality(self, ohlcv: pd.DataFrame, check_index: int = -1, cut: int = 50) -> bool:
        """Assert features are causal by comparing a prefix vs the full frame.

        Recomputes features on ``ohlcv`` and on ``ohlcv.iloc[:check_index-... ]``
        and verifies the overlapping row is identical. Returns True on success,
        raises ``AssertionError`` otherwise.
        """
        full = self.build(ohlcv)
        t = len(full) + check_index if check_index < 0 else check_index
        prefix = self.build(ohlcv.iloc[: t + 1])
        a = full.iloc[t]
        b = prefix.iloc[t]
        mask = a.notna() & b.notna()
        if not np.allclose(a[mask].values, b[mask].values, rtol=1e-9, atol=1e-9):
            raise AssertionError("Non-causal feature detected: prefix != full at overlapping bar")
        return True

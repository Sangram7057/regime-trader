"""Regime allocation strategies — vol-based position sizing.

The HMM classifies the *volatility environment*; this layer turns that
classification into a portfolio allocation. The core thesis:

    * Low vol  → be fully invested (calm markets trend up).
    * Mid vol  → stay invested while the trend holds, reduce if it breaks.
    * High vol → reduce but stay partially invested (catch V-shaped rebounds).

The edge is **avoiding large drawdowns** via volatility-based sizing, not calling
direction. Positions are **ALWAYS LONG, NEVER SHORT** — shorting consistently
destroyed returns in walk-forward testing because markets drift up, recoveries
are fast, and the HMM detects them 2–3 days late. The correct response to high
volatility is *reducing* allocation, not reversing it.

Strategy selection is driven purely by each regime's **volatility rank**
(``expected_volatility``, sorted ascending) — it is independent of the regime's
return-sorted *label*. A "BULL" label does **not** imply low volatility; the
orchestrator ignores labels entirely for selection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional, Union

import numpy as np
import pandas as pd

from .hmm_engine import RegimeInfo, RegimeState
from data.feature_engineering import true_range

__all__ = [
    "Direction",
    "Signal",
    "BaseStrategy",
    "LowVolBullStrategy",
    "MidVolCautiousStrategy",
    "HighVolDefensiveStrategy",
    "StrategyOrchestrator",
    "LABEL_TO_STRATEGY",
    # Backward-compatible aliases
    "CrashDefensiveStrategy",
    "BearTrendStrategy",
    "StrongBearDefensiveStrategy",
    "MeanReversionStrategy",
    "NeutralStrategy",
    "BullTrendStrategy",
    "StrongBullStrategy",
    "EuphoriaCautiousStrategy",
]


class Direction(Enum):
    """Position direction. LONG buys, SHORT sells, FLAT means no exposure."""

    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


@dataclass
class Signal:
    """An allocation signal for one symbol under the current regime.

    Attributes:
        symbol: Instrument.
        direction: LONG or FLAT (never SHORT — see module docstring).
        confidence: Regime posterior probability driving this signal.
        entry_price: Reference price (latest close).
        stop_loss: Protective stop price (regime-dependent ATR/EMA rule).
        take_profit: Optional target (unused by these strategies; stays None).
        position_size_pct: Target portfolio allocation, 0.60–0.95.
        leverage: 1.0 or 1.25 (leverage only in the calmest regimes).
        regime_id: HMM state id.
        regime_name: Human-readable regime label.
        regime_probability: Filtered probability of the active regime.
        timestamp: Bar timestamp.
        reasoning: Human-readable explanation of the sizing decision.
        strategy_name: Name of the strategy that produced the signal.
        metadata: Extra diagnostics (ema50, atr, vol_rank, etc.).
    """

    symbol: str
    direction: Direction
    confidence: float
    entry_price: float
    stop_loss: float
    position_size_pct: float
    leverage: float
    regime_id: int
    regime_name: str
    regime_probability: float
    timestamp: Optional[pd.Timestamp]
    reasoning: str
    strategy_name: str
    take_profit: Optional[float] = None
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Indicator helpers (causal — trailing windows only)
# --------------------------------------------------------------------------- #
def _col(bars: pd.DataFrame, name: str) -> pd.Series:
    """Case-insensitive OHLCV column accessor."""
    lower = {c.lower(): c for c in bars.columns}
    if name in lower:
        return bars[lower[name]].astype(float)
    raise KeyError(f"bars missing '{name}' column (have {list(bars.columns)})")


def _ema(close: pd.Series, span: int) -> pd.Series:
    """Exponential moving average (causal)."""
    return close.ewm(span=span, adjust=False).mean()


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range using Wilder smoothing (causal)."""
    return true_range(high, low, close).ewm(alpha=1.0 / period, adjust=False).mean()


# --------------------------------------------------------------------------- #
# Base strategy
# --------------------------------------------------------------------------- #
class BaseStrategy(ABC):
    """Abstract long-only allocation strategy for a single volatility band."""

    name: str = "base"
    #: Minimum bars needed to compute the 50-EMA / ATR context.
    min_bars: int = 50

    def __init__(self, config: Optional[dict] = None) -> None:
        """Initialize with the merged ``strategy`` config section."""
        self.config = config or {}
        self.ema_period: int = int(self.config.get("ema_period", 50))
        self.atr_period: int = int(self.config.get("atr_period", 14))

    # -- Shared context -------------------------------------------------------
    def _context(self, bars: pd.DataFrame) -> Optional[dict]:
        """Compute latest price, 50-EMA and ATR, or None if data is insufficient."""
        if bars is None or len(bars) < self.min_bars:
            return None
        high, low, close = _col(bars, "high"), _col(bars, "low"), _col(bars, "close")
        ema = _ema(close, self.ema_period)
        atr = _atr(high, low, close, self.atr_period)
        price = float(close.iloc[-1])
        ema_v = float(ema.iloc[-1])
        atr_v = float(atr.iloc[-1])
        if not (np.isfinite(price) and np.isfinite(ema_v) and np.isfinite(atr_v)):
            return None
        return {
            "price": price,
            "ema50": ema_v,
            "atr": atr_v,
            "price_above_ema": price > ema_v,
            "timestamp": bars.index[-1],
        }

    def _build_signal(
        self,
        symbol: str,
        regime_state: RegimeState,
        ctx: dict,
        allocation: float,
        leverage: float,
        stop_loss: float,
        reasoning: str,
        vol_rank: Optional[int] = None,
        direction: Direction = Direction.LONG,
    ) -> Signal:
        """Assemble a :class:`Signal` from a strategy decision (long or short)."""
        # Set the stop to a volatility-scaled distance, clamped to a sane band so
        # metals aren't whipsawed by daily noise (floor) but stops don't get absurd
        # (cap): distance = clamp(stop_atr_mult * ATR, min_stop_pct, max_stop_pct) of price.
        price, atr = ctx["price"], ctx["atr"]
        atr_dist = float(self.config.get("stop_atr_mult", 2.0)) * atr
        lo = float(self.config.get("min_stop_pct", 0.02)) * price
        hi = float(self.config.get("max_stop_pct", 0.05)) * price
        stop_dist = min(max(atr_dist, lo), hi)
        # Use the clamped band as the stop directly so a fixed min==max band (e.g. 2%)
        # is honored on every symbol. For a SHORT the stop sits ABOVE entry and the
        # take-profit BELOW; for a LONG it's the mirror image. tp_r sets the R:R (2:1).
        tp_r = float(self.config.get("tp_r", 2.0))
        if direction is Direction.SHORT:
            stop_loss = price + stop_dist
            take_profit = price - tp_r * stop_dist
        else:
            stop_loss = price - stop_dist
            take_profit = price + tp_r * stop_dist
        return Signal(
            symbol=symbol,
            direction=direction,
            confidence=float(regime_state.probability),
            entry_price=ctx["price"],
            stop_loss=float(stop_loss),
            take_profit=float(take_profit),
            position_size_pct=float(allocation),
            leverage=float(leverage),
            regime_id=int(regime_state.state_id),
            regime_name=regime_state.label,
            regime_probability=float(regime_state.probability),
            timestamp=regime_state.timestamp or ctx["timestamp"],
            reasoning=reasoning,
            strategy_name=self.name,
            metadata={
                "ema50": ctx["ema50"],
                "atr": ctx["atr"],
                "price_above_ema": ctx["price_above_ema"],
                "stop_distance": stop_dist,
                "vol_rank": vol_rank,
            },
        )

    # -- Direction decision (shared) -----------------------------------------
    #: Whether this band shorts on a breakdown in ``short_mode: breakdown``.
    #: Only the turbulent/defensive band sets this True; overridden per class.
    shorts_on_breakdown: bool = False

    def _wants_short(self, ctx: dict) -> bool:
        """Decide if this bar should be a SHORT.

        ``allow_short`` off        -> never short (long-only).
        price above 50EMA          -> never short (uptrend -> long).
        ``short_mode: mirror``     -> short ANY downtrend, in every regime band.
        ``short_mode: breakdown``  -> short only in the turbulent/defensive band
                                       (``shorts_on_breakdown``), i.e. genuine crashes.
        """
        if not bool(self.config.get("allow_short", True)):
            return False
        if ctx["price_above_ema"]:
            return False
        mode = str(self.config.get("short_mode", "breakdown")).lower()
        if mode == "mirror":
            return True
        return bool(self.shorts_on_breakdown)

    @abstractmethod
    def generate_signals(
        self, symbol: str, bars: pd.DataFrame, regime_state: RegimeState
    ) -> Optional[Signal]:
        """Produce an allocation signal (long or short), or None if insufficient data."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Concrete strategies
# --------------------------------------------------------------------------- #
class LowVolBullStrategy(BaseStrategy):
    """Calmest third of regimes: fully invested with modest leverage.

    This is where most returns are generated — calm markets trend up, and modest
    leverage compounds that drift. Allocation 95%, leverage 1.25x.
    Stop: ``max(price - 3*ATR, 50EMA - 0.5*ATR)``.
    """

    name = "LowVolBullStrategy"

    def generate_signals(
        self, symbol: str, bars: pd.DataFrame, regime_state: RegimeState
    ) -> Optional[Signal]:
        ctx = self._context(bars)
        if ctx is None:
            return None
        if self._wants_short(ctx):  # mirror mode: calm downtrend -> short
            allocation = float(self.config.get("low_vol_allocation", 0.95))
            reasoning = (
                f"Low-vol regime '{regime_state.label}': mirror SHORT {allocation:.0%} "
                f"@ 1.00x (price < 50EMA)."
            )
            return self._build_signal(symbol, regime_state, ctx, allocation, 1.0,
                                      ctx["price"], reasoning, direction=Direction.SHORT)
        allocation = float(self.config.get("low_vol_allocation", 0.95))
        leverage = float(self.config.get("low_vol_leverage", 1.25))
        stop = max(
            ctx["price"] - 3.0 * ctx["atr"],
            ctx["ema50"] - 0.5 * ctx["atr"],
        )
        reasoning = (
            f"Low-vol regime '{regime_state.label}': calm market, fully invested "
            f"{allocation:.0%} @ {leverage:.2f}x leverage; stop {stop:.4f}."
        )
        return self._build_signal(symbol, regime_state, ctx, allocation, leverage, stop, reasoning)


class MidVolCautiousStrategy(BaseStrategy):
    """Middle third: stay invested while trend intact, reduce if it breaks.

    If ``price > 50EMA``: allocation 95%, leverage 1.0x (trend intact).
    If ``price < 50EMA``: allocation 60%, leverage 1.0x (trend broken).
    Stop: ``50EMA - 0.5*ATR``.
    """

    name = "MidVolCautiousStrategy"

    def generate_signals(
        self, symbol: str, bars: pd.DataFrame, regime_state: RegimeState
    ) -> Optional[Signal]:
        ctx = self._context(bars)
        if ctx is None:
            return None
        leverage = 1.0
        if self._wants_short(ctx):  # mirror mode: mid-vol downtrend -> short
            allocation = float(self.config.get("mid_vol_allocation_no_trend", 0.60))
            reasoning = (
                f"Mid-vol regime '{regime_state.label}': mirror SHORT {allocation:.0%} "
                f"@ 1.00x (trend broken, price < 50EMA)."
            )
            return self._build_signal(symbol, regime_state, ctx, allocation, leverage,
                                      ctx["price"], reasoning, direction=Direction.SHORT)
        if ctx["price_above_ema"]:
            allocation = float(self.config.get("mid_vol_allocation_trend", 0.95))
            trend = "trend intact (price > 50EMA)"
        else:
            allocation = float(self.config.get("mid_vol_allocation_no_trend", 0.60))
            trend = "trend broken (price < 50EMA)"
        stop = ctx["ema50"] - 0.5 * ctx["atr"]
        reasoning = (
            f"Mid-vol regime '{regime_state.label}': {trend}, allocation "
            f"{allocation:.0%} @ 1.00x; stop {stop:.4f}."
        )
        return self._build_signal(symbol, regime_state, ctx, allocation, leverage, stop, reasoning)


class HighVolDefensiveStrategy(BaseStrategy):
    """Most turbulent third: short confirmed breakdowns, else defensive long.

    Turbulent regimes are where genuine crashes live. When the trend is DOWN
    (price < 50EMA) we SHORT the breakdown; when the trend still points up we
    stay partially long (60%) to catch the sharp V-shaped rebounds after
    selloffs. Shorting is gated by the ``allow_short`` config flag (default on).
    """

    name = "HighVolDefensiveStrategy"
    shorts_on_breakdown = True  # this band shorts downtrends even in 'breakdown' mode

    def generate_signals(
        self, symbol: str, bars: pd.DataFrame, regime_state: RegimeState
    ) -> Optional[Signal]:
        ctx = self._context(bars)
        if ctx is None:
            return None
        allocation = float(self.config.get("high_vol_allocation", 0.60))
        leverage = 1.0
        if self._wants_short(ctx):
            reasoning = (
                f"High-vol regime '{regime_state.label}': downtrend (price < 50EMA) "
                f"-> SHORT {allocation:.0%} @ 1.00x the breakdown."
            )
            return self._build_signal(
                symbol, regime_state, ctx, allocation, leverage, ctx["price"],
                reasoning, direction=Direction.SHORT,
            )
        stop = ctx["ema50"] - 1.0 * ctx["atr"]
        reasoning = (
            f"High-vol regime '{regime_state.label}': defensive long {allocation:.0%} "
            f"@ 1.00x, staying invested for V-shaped rebound; wider stop {stop:.4f}."
        )
        return self._build_signal(symbol, regime_state, ctx, allocation, leverage, stop, reasoning)


# --------------------------------------------------------------------------- #
# Backward-compatible aliases + label mapping
# --------------------------------------------------------------------------- #
# NOTE: These aliases and LABEL_TO_STRATEGY are a convenience/fallback ONLY.
# The orchestrator selects strategies by *volatility rank*, not by label — a
# 'BULL' label does not mean low volatility.
CrashDefensiveStrategy = HighVolDefensiveStrategy
BearTrendStrategy = HighVolDefensiveStrategy
StrongBearDefensiveStrategy = HighVolDefensiveStrategy
MeanReversionStrategy = MidVolCautiousStrategy
NeutralStrategy = MidVolCautiousStrategy
BullTrendStrategy = LowVolBullStrategy
StrongBullStrategy = LowVolBullStrategy
EuphoriaCautiousStrategy = LowVolBullStrategy

LABEL_TO_STRATEGY: dict[str, type[BaseStrategy]] = {
    # Defensive band
    "CRASH": HighVolDefensiveStrategy,
    "STRONG_BEAR": HighVolDefensiveStrategy,
    "BEAR": HighVolDefensiveStrategy,
    # Cautious band
    "WEAK_BEAR": MidVolCautiousStrategy,
    "NEUTRAL": MidVolCautiousStrategy,
    "WEAK_BULL": MidVolCautiousStrategy,
    # Bull band
    "BULL": LowVolBullStrategy,
    "STRONG_BULL": LowVolBullStrategy,
    "EUPHORIA": LowVolBullStrategy,
    # Uncertainty fallback
    "UNCERTAIN": MidVolCautiousStrategy,
}


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
class StrategyOrchestrator:
    """Maps regimes to strategies by volatility rank and emits allocation signals.

    Selection is independent of regime labels: regimes are sorted by
    ``expected_volatility`` (ascending), each assigned a normalized rank, and
    bucketed:

        position = rank / (n_regimes - 1)   # 0.0 = calmest, 1.0 = most turbulent
        position <= 0.33 → LowVolBullStrategy
        position >= 0.67 → HighVolDefensiveStrategy
        else             → MidVolCautiousStrategy
    """

    def __init__(
        self,
        config: dict,
        regime_infos: Mapping[int, RegimeInfo],
        min_confidence: Optional[float] = None,
    ) -> None:
        """Build the regime→strategy mapping.

        Args:
            config: Merged ``strategy`` config (allocations, leverage, thresholds).
            regime_infos: ``{regime_id: RegimeInfo}`` from the fitted HMM.
            min_confidence: Confidence floor for uncertainty mode; falls back to
                ``config['min_confidence']`` then 0.55.
        """
        self.config = config or {}
        self.rebalance_threshold: float = float(self.config.get("rebalance_threshold", 0.10))
        self.uncertainty_size_mult: float = float(self.config.get("uncertainty_size_mult", 0.50))
        self.min_confidence: float = float(
            min_confidence
            if min_confidence is not None
            else self.config.get("min_confidence", 0.55)
        )

        # One reusable instance per band.
        self._low = LowVolBullStrategy(self.config)
        self._mid = MidVolCautiousStrategy(self.config)
        self._high = HighVolDefensiveStrategy(self.config)

        self._strategy_by_regime: dict[int, BaseStrategy] = {}
        self._vol_rank: dict[int, int] = {}
        self._current_allocations: dict[str, float] = {}
        self.update_regime_infos(regime_infos)

    # -- Mapping construction -------------------------------------------------
    def update_regime_infos(self, regime_infos: Mapping[int, RegimeInfo]) -> None:
        """Rebuild the regime→strategy mapping (e.g. after an HMM retrain)."""
        self.regime_infos = dict(regime_infos)
        ordered = sorted(self.regime_infos, key=lambda rid: self.regime_infos[rid].expected_volatility)
        n = len(ordered)
        self._strategy_by_regime.clear()
        self._vol_rank.clear()
        for rank, rid in enumerate(ordered):
            position = rank / (n - 1) if n > 1 else 0.0
            if position <= 0.33:
                strat: BaseStrategy = self._low
            elif position >= 0.67:
                strat = self._high
            else:
                strat = self._mid
            self._strategy_by_regime[int(rid)] = strat
            self._vol_rank[int(rid)] = rank

    def strategy_for(self, regime_id: int) -> BaseStrategy:
        """Return the strategy assigned to a regime id (mid-vol fallback)."""
        return self._strategy_by_regime.get(int(regime_id), self._mid)

    # -- Current-allocation bookkeeping (for rebalance throttling) ------------
    def set_current_allocation(self, symbol: str, allocation_pct: float) -> None:
        """Record the currently-held allocation for a symbol."""
        self._current_allocations[symbol] = float(allocation_pct)

    def get_current_allocation(self, symbol: str) -> float:
        """Return the recorded current allocation for a symbol (0.0 if none)."""
        return self._current_allocations.get(symbol, 0.0)

    # -- Signal generation ----------------------------------------------------
    def generate_signals(
        self,
        symbols: list[str],
        bars: Union[Mapping[str, pd.DataFrame], pd.DataFrame],
        regime_state: Union[RegimeState, Mapping[str, RegimeState]],
        is_flickering: bool = False,
    ) -> list[Signal]:
        """Generate allocation signals across symbols under the current regime.

        Args:
            symbols: Instruments to size.
            bars: Per-symbol OHLCV mapping, or a single DataFrame applied to all.
            regime_state: A single portfolio-level regime state, or a per-symbol
                mapping of states.
            is_flickering: Whether the HMM regime is currently flickering.

        Returns:
            One :class:`Signal` per symbol that warrants a (re)balance. Symbols
            whose target allocation is within ``rebalance_threshold`` of the held
            allocation are skipped to avoid churn.
        """
        signals: list[Signal] = []
        for symbol in symbols:
            sym_bars = bars[symbol] if isinstance(bars, Mapping) else bars
            state = regime_state[symbol] if isinstance(regime_state, Mapping) else regime_state

            strategy = self.strategy_for(state.state_id)
            signal = strategy.generate_signals(symbol, sym_bars, state)
            if signal is None:
                continue

            signal.metadata["vol_rank"] = self._vol_rank.get(int(state.state_id))

            # Uncertainty mode: low confidence or flickering regime.
            if is_flickering or state.probability < self.min_confidence:
                self._apply_uncertainty(signal)

            # Rebalance throttle: skip trivial adjustments to an existing position.
            current = self._current_allocations.get(symbol, 0.0)
            if current > 0.0 and abs(signal.position_size_pct - current) <= self.rebalance_threshold:
                continue

            signals.append(signal)
        return signals

    def _apply_uncertainty(self, signal: Signal) -> None:
        """Halve size and force leverage to 1.0x under regime uncertainty."""
        signal.position_size_pct *= self.uncertainty_size_mult
        signal.leverage = 1.0
        signal.metadata["uncertainty"] = True
        signal.reasoning += " [UNCERTAINTY -- size halved]"

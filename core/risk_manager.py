"""Risk manager — independent, defense-in-depth risk governor with veto power.

This layer operates **independently of the HMM**. Even if regime detection fails
completely, the circuit breakers here fire on *actual realized P&L* and drawdown.
The risk manager has **absolute veto power** over any signal: no order reaches the
broker unless it passes every check below.

Layers (each can reject or shrink a signal):
    1. Circuit breakers (daily/weekly/peak drawdown) — fire on P&L, not regime.
    2. Order validation (tradeable, spread, buying power, duplicates).
    3. Position-level risk (mandatory stop, 1%/trade sizing, gap risk).
    4. Portfolio limits (single 15%, total 80%, sector 30%, concurrency, daily count).
    5. Correlation checks (>0.70 halve, >0.85 reject).
    6. Leverage governors (hard 1.25x cap on vol-normalized notional; forced 1.0x).

All thresholds come from the ``risk`` section of ``settings.yaml``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import pandas as pd

from .regime_strategies import Direction, Signal

logger = logging.getLogger("regime_trader.risk")


# --------------------------------------------------------------------------- #
# Reference data (MT5 contract sizes — never assume 1.0)
# --------------------------------------------------------------------------- #
CONTRACT_SIZES: dict[str, float] = {
    "XAUUSD": 100.0,     # gold, 100 oz/lot
    "XAGUSD": 5000.0,    # silver, 5,000 oz/lot
    "XPTUSD": 100.0,     # platinum, 100 oz/lot
    "UK100": 10.0,
    "JPN225": 100.0,
    "US30": 1.0,
    "NAS100": 1.0,
    "SPX500": 1.0,
    "GER30": 25.0,
}
DEFAULT_FX_CONTRACT = 100_000.0  # standard FX lot

# Index symbols treated as their own asset (quote currency USD unless noted).
INDEX_SYMBOLS = {"US30", "NAS100", "SPX500", "GER30", "UK100", "JPN225"}


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class RiskAction(Enum):
    """Governor decisions returned to the trading loop."""

    NORMAL = "normal"
    REDUCE = "reduce"
    HALT = "halt"
    SHUTDOWN = "shutdown"


class BreakerType(Enum):
    """Circuit-breaker trigger types."""

    DAILY_DD_REDUCE = "daily_dd_reduce"
    DAILY_DD_HALT = "daily_dd_halt"
    WEEKLY_DD_REDUCE = "weekly_dd_reduce"
    WEEKLY_DD_HALT = "weekly_dd_halt"
    PEAK_DD_HALT = "peak_dd_halt"


# --------------------------------------------------------------------------- #
# State dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class Position:
    """An open position as seen by the risk manager.

    Attributes:
        symbol: Instrument.
        direction: LONG or SHORT (this system is long-only, but netting supports both).
        size_pct: Capital committed as a fraction of equity (signed: long positive).
        leverage: Per-position leverage applied.
        entry_price: Average entry price.
        stop_loss: Protective stop price.
        ann_vol: Annualized volatility of the instrument (for vol-normalization).
        sector: Sector/cluster tag for correlated-exposure limits.
        opened_at: Open timestamp.
    """

    symbol: str
    direction: Direction
    size_pct: float
    leverage: float = 1.0
    entry_price: float = 0.0
    stop_loss: float = 0.0
    ann_vol: Optional[float] = None
    sector: Optional[str] = None
    opened_at: Optional[pd.Timestamp] = None

    @property
    def signed_size(self) -> float:
        """Capital fraction signed by direction."""
        return self.size_pct if self.direction is Direction.LONG else -self.size_pct


@dataclass
class MarketConditions:
    """Per-symbol market state used by order validation / market circuit breakers."""

    tradeable: bool = True
    spread_pct: float = 0.0
    trade_mode_full: bool = True          # SYMBOL_TRADE_MODE == FULL
    session_open: bool = True
    minutes_to_boundary: float = 999.0    # minutes to a session boundary
    is_rollover: bool = False             # 23:00–01:00 rollover window
    is_triple_swap_wed: bool = False
    crypto_weekend_gap: bool = False
    spread_vs_median: float = 1.0         # spread / median spread
    tick_stale: bool = False
    margin_ok: bool = True                # order_calc_margin cross-check passed


@dataclass
class PortfolioState:
    """Snapshot of portfolio state consumed by :meth:`RiskManager.validate_signal`."""

    equity: float
    cash: float
    buying_power: float
    positions: list[Position] = field(default_factory=list)
    daily_pnl: float = 0.0
    weekly_pnl: float = 0.0
    peak_equity: float = 0.0
    daily_start_equity: float = 0.0
    weekly_start_equity: float = 0.0
    trades_today: int = 0
    flicker_rate: int = 0
    regime_uncertain: bool = False
    margin_level: float = 10.0            # equity/used_margin (10.0 == 1000%)
    current_regime: Optional[str] = None  # HMM regime label at decision time (for logs)
    timestamp: Optional[pd.Timestamp] = None
    recent_orders: list[tuple[str, Direction, pd.Timestamp]] = field(default_factory=list)
    correlations: dict[tuple[str, str], float] = field(default_factory=dict)
    market: dict[str, MarketConditions] = field(default_factory=dict)

    @property
    def drawdown(self) -> float:
        """Fractional drawdown from peak equity (>= 0)."""
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, (self.peak_equity - self.equity) / self.peak_equity)


@dataclass
class RiskDecision:
    """Result of validating a signal.

    Attributes:
        approved: Whether the (possibly modified) signal may be sent.
        modified_signal: The signal after risk adjustments (None if rejected).
        rejection_reason: Why it was rejected (None if approved).
        modifications: Human-readable list of adjustments applied.
        action: The governing :class:`RiskAction`.
        close_all: True when a halt requires flattening all positions.
    """

    approved: bool
    modified_signal: Optional[Signal] = None
    rejection_reason: Optional[str] = None
    modifications: list[str] = field(default_factory=list)
    action: RiskAction = RiskAction.NORMAL
    close_all: bool = False


# --------------------------------------------------------------------------- #
# Circuit breaker
# --------------------------------------------------------------------------- #
@dataclass
class BreakerStatus:
    """Outcome of a circuit-breaker evaluation."""

    action: RiskAction
    size_multiplier: float
    close_all: bool
    halted: bool
    triggers: list[BreakerType]
    reason: Optional[str]


class CircuitBreaker:
    """Drawdown circuit breakers that fire on realized P&L, independent of regime."""

    def __init__(self, config: dict, lock_path: Optional[Path] = None) -> None:
        """Initialize from the ``risk`` config section."""
        self.config = config or {}
        self.daily_dd_reduce = float(self.config.get("daily_dd_reduce", 0.02))
        self.daily_dd_halt = float(self.config.get("daily_dd_halt", 0.03))
        self.weekly_dd_reduce = float(self.config.get("weekly_dd_reduce", 0.05))
        self.weekly_dd_halt = float(self.config.get("weekly_dd_halt", 0.07))
        self.max_dd_from_peak = float(self.config.get("max_dd_from_peak", 0.10))
        self.lock_path = Path(lock_path or self.config.get("halt_lock_file", "trading_halted.lock"))

        self._daily_halted = False
        self._weekly_halted = False
        self._history: list[dict] = []

    # -- evaluation -----------------------------------------------------------
    def check(self, state: PortfolioState) -> BreakerStatus:
        """Evaluate all drawdown tiers for the current portfolio state."""
        # Hard shutdown if the persistent lock file exists (manual delete to resume).
        if self.lock_path.exists():
            return BreakerStatus(RiskAction.SHUTDOWN, 0.0, False, True, [BreakerType.PEAK_DD_HALT],
                                 f"trading halted by lock file {self.lock_path} (manual delete to resume)")

        daily_dd = self._loss_fraction(state.daily_start_equity, state.equity)
        weekly_dd = self._loss_fraction(state.weekly_start_equity, state.equity)
        peak_dd = state.drawdown

        triggers: list[BreakerType] = []
        action = RiskAction.NORMAL
        size_mult = 1.0
        close_all = False
        reason = None

        # Peak drawdown → permanent shutdown + lock file (highest priority).
        if peak_dd >= self.max_dd_from_peak:
            triggers.append(BreakerType.PEAK_DD_HALT)
            self._write_lock(state, peak_dd)
            self._log(BreakerType.PEAK_DD_HALT, peak_dd, state, closed=True)
            return BreakerStatus(RiskAction.SHUTDOWN, 0.0, True, True, triggers,
                                 f"peak drawdown {peak_dd:.2%} >= {self.max_dd_from_peak:.2%}: SHUTDOWN")

        # Halt tiers → close all, halt for the period.
        if daily_dd >= self.daily_dd_halt or self._daily_halted:
            triggers.append(BreakerType.DAILY_DD_HALT)
            self._daily_halted = True
            action, size_mult, close_all = RiskAction.HALT, 0.0, True
            reason = f"daily drawdown {daily_dd:.2%} >= {self.daily_dd_halt:.2%}: HALT for the day"
            self._log(BreakerType.DAILY_DD_HALT, daily_dd, state, closed=True)
        if weekly_dd >= self.weekly_dd_halt or self._weekly_halted:
            triggers.append(BreakerType.WEEKLY_DD_HALT)
            self._weekly_halted = True
            action, size_mult, close_all = RiskAction.HALT, 0.0, True
            reason = f"weekly drawdown {weekly_dd:.2%} >= {self.weekly_dd_halt:.2%}: HALT for the week"
            self._log(BreakerType.WEEKLY_DD_HALT, weekly_dd, state, closed=True)

        if action is RiskAction.HALT:
            return BreakerStatus(action, 0.0, True, True, triggers, reason)

        # Reduce tiers → halve sizes for the rest of the period.
        if daily_dd >= self.daily_dd_reduce:
            triggers.append(BreakerType.DAILY_DD_REDUCE)
            action, size_mult = RiskAction.REDUCE, min(size_mult, 0.5)
            reason = f"daily drawdown {daily_dd:.2%} >= {self.daily_dd_reduce:.2%}: sizes halved"
            self._log(BreakerType.DAILY_DD_REDUCE, daily_dd, state, closed=False)
        if weekly_dd >= self.weekly_dd_reduce:
            triggers.append(BreakerType.WEEKLY_DD_REDUCE)
            action, size_mult = RiskAction.REDUCE, min(size_mult, 0.5)
            reason = f"weekly drawdown {weekly_dd:.2%} >= {self.weekly_dd_reduce:.2%}: sizes halved"
            self._log(BreakerType.WEEKLY_DD_REDUCE, weekly_dd, state, closed=False)

        return BreakerStatus(action, size_mult, close_all, False, triggers, reason)

    def update(self, pnl: float, equity: Optional[float] = None) -> None:
        """Record a P&L observation (for history/telemetry)."""
        self._history.append({"type": "update", "pnl": pnl, "equity": equity})

    def reset_daily(self) -> None:
        """Clear the daily halt latch (call at the start of a new trading day)."""
        self._daily_halted = False

    def reset_weekly(self) -> None:
        """Clear the weekly halt latch (call at the start of a new trading week)."""
        self._weekly_halted = False

    def get_history(self) -> list[dict]:
        """Return the chronological list of breaker triggers/updates."""
        return list(self._history)

    def is_halted(self) -> bool:
        """True if a persistent (peak-DD) halt lock is present."""
        return self.lock_path.exists()

    def clear_halt(self) -> None:
        """Manually remove the halt lock file to resume trading."""
        if self.lock_path.exists():
            self.lock_path.unlink()

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _loss_fraction(start_equity: float, equity: float) -> float:
        if start_equity <= 0:
            return 0.0
        return max(0.0, (start_equity - equity) / start_equity)

    def _write_lock(self, state: PortfolioState, peak_dd: float) -> None:
        try:
            self.lock_path.write_text(
                f"HALTED peak_dd={peak_dd:.4f} equity={state.equity:.2f} "
                f"regime={state.current_regime} ts={state.timestamp}\n"
                "Delete this file to resume trading.\n",
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to write halt lock %s: %s", self.lock_path, exc)

    def _log(self, breaker: BreakerType, dd: float, state: PortfolioState, closed: bool) -> None:
        n_pos = len(state.positions)
        record = {
            "breaker": breaker.value,
            "drawdown": dd,
            "equity": state.equity,
            "positions_closed": n_pos if closed else 0,
            "hmm_regime": state.current_regime,   # track whether the HMM was wrong
            "timestamp": str(state.timestamp),
        }
        self._history.append(record)
        logger.warning(
            "CIRCUIT BREAKER %s | dd=%.2f%% equity=%.2f positions_closed=%d hmm_regime=%s",
            breaker.value, dd * 100, state.equity, record["positions_closed"], state.current_regime,
        )


# --------------------------------------------------------------------------- #
# Risk manager
# --------------------------------------------------------------------------- #
class RiskManager:
    """Independent risk governor with absolute veto power over signals."""

    def __init__(self, config: dict, circuit_breaker: Optional[CircuitBreaker] = None) -> None:
        """Initialize from the ``risk`` config section."""
        self.config = config or {}
        # Portfolio limits
        self.max_risk_per_trade = float(self.config.get("max_risk_per_trade", 0.01))
        self.max_exposure = float(self.config.get("max_exposure", 0.80))
        self.max_leverage = float(self.config.get("max_leverage", 1.25))
        self.max_single_position = float(self.config.get("max_single_position", 0.15))
        self.max_correlated_exposure = float(self.config.get("max_correlated_exposure", 0.30))
        self.max_concurrent = int(self.config.get("max_concurrent", 5))
        self.max_daily_trades = int(self.config.get("max_daily_trades", 20))
        # Position sizing
        self.min_position_usd = float(self.config.get("min_position_usd", 100.0))
        self.gap_multiplier = float(self.config.get("gap_multiplier", 3.0))
        self.overnight_gap_risk = float(self.config.get("overnight_gap_risk", 0.02))
        # Correlation
        self.correlation_reduce = float(self.config.get("correlation_reduce", 0.70))
        self.correlation_reject = float(self.config.get("correlation_reject", 0.85))
        # Leverage governors
        self.default_leverage = float(self.config.get("default_leverage", 1.0))
        self.vol_reference = float(self.config.get("vol_reference", 0.07))
        self.max_currency_exposure = float(self.config.get("max_currency_exposure", 0.60))
        self.leverage_downgrade_clusters = int(self.config.get("leverage_downgrade_clusters", 3))
        self.margin_level_floor = float(self.config.get("margin_level_floor", 5.0))
        # Order validation
        self.max_spread_pct = float(self.config.get("max_spread_pct", 0.005))
        self.duplicate_window_seconds = float(self.config.get("duplicate_window_seconds", 60.0))

        self.circuit_breaker = circuit_breaker or CircuitBreaker(self.config)

    # ===================================================================== #
    # Main entry point
    # ===================================================================== #
    def validate_signal(self, signal: Signal, portfolio_state: PortfolioState) -> RiskDecision:
        """Validate (and possibly shrink) a signal; the risk manager may veto it.

        Returns a :class:`RiskDecision`. When rejected, ``modified_signal`` is None
        and ``rejection_reason`` explains why. When approved, ``modified_signal``
        carries the risk-adjusted ``position_size_pct`` / ``leverage``.
        """
        mods: list[str] = []
        state = portfolio_state

        # --- 1. Circuit breakers (independent of the HMM) --------------------
        breaker = self.circuit_breaker.check(state)
        if breaker.action in (RiskAction.HALT, RiskAction.SHUTDOWN):
            return RiskDecision(False, None, breaker.reason, mods, breaker.action, breaker.close_all)
        size_multiplier = breaker.size_multiplier
        if breaker.action is RiskAction.REDUCE:
            mods.append(f"circuit breaker: {breaker.reason}")

        # --- 2. Order validation --------------------------------------------
        ok, reason = self._validate_order(signal, state)
        if not ok:
            return self._reject(reason, mods)

        # --- 3. Mandatory stop-loss -----------------------------------------
        gap = self._stop_distance(signal)
        if gap is None:
            return self._reject("position has no valid stop-loss (refused)", mods)

        # --- 4. Position sizing (1%/trade, regime cap, 15% cap, gap risk) ----
        exposure, size_mods = self._size_exposure(signal, state, gap)
        mods.extend(size_mods)

        # --- 5. Correlation --------------------------------------------------
        corr_mult, corr_reason = self._correlation_factor(signal, state)
        if corr_mult == 0.0:
            return self._reject(corr_reason, mods)
        if corr_mult < 1.0:
            exposure *= corr_mult
            mods.append(corr_reason)

        # --- 6. Portfolio limits (concurrency, daily count, total, sector) ---
        ok, reason = self._check_counts(signal, state)
        if not ok:
            return self._reject(reason, mods)
        exposure, port_mods, port_reason = self._apply_portfolio_caps(signal, state, exposure)
        mods.extend(port_mods)
        if exposure <= 0.0:
            return self._reject(port_reason or "no capacity within portfolio exposure limits", mods)

        # Apply the circuit-breaker size multiplier last.
        exposure *= size_multiplier
        if size_multiplier < 1.0:
            mods.append(f"size x{size_multiplier:.2f} (circuit breaker reduce)")

        # --- 7. Leverage governors (hard 1.25x on vol-normalized notional) ---
        leverage, lev_mods = self._resolve_leverage(signal, state, exposure)
        mods.extend(lev_mods)

        # Re-assert leverage cap after any forcing; reduce exposure if needed.
        exposure, lev_assert = self._enforce_leverage_cap(signal, state, exposure, leverage)
        mods.extend(lev_assert)
        if exposure <= 0.0:
            return self._reject("cannot satisfy 1.25x portfolio leverage cap", mods)

        # --- Minimum position size ------------------------------------------
        if exposure * state.equity < self.min_position_usd:
            return self._reject(
                f"position ${exposure * state.equity:,.0f} below minimum ${self.min_position_usd:,.0f}", mods
            )

        # --- Build the risk-adjusted signal ---------------------------------
        new_position_pct = exposure / leverage if leverage > 0 else exposure
        modified = replace(signal, position_size_pct=new_position_pct, leverage=leverage)
        action = RiskAction.REDUCE if (size_multiplier < 1.0 or mods) else RiskAction.NORMAL
        logger.info(
            "APPROVED %s %s size=%.3f lev=%.2f (%d modifications)",
            signal.symbol, signal.direction.value, new_position_pct, leverage, len(mods),
        )
        return RiskDecision(True, modified, None, mods, action, False)

    # ===================================================================== #
    # 2. Order validation
    # ===================================================================== #
    def _validate_order(self, signal: Signal, state: PortfolioState) -> tuple[bool, Optional[str]]:
        """Check tradeable status, spread, buying power, duplicates, market gates."""
        if state.buying_power <= 0:
            return False, "no buying power"

        mc = state.market.get(signal.symbol)
        if mc is not None:
            if not mc.tradeable or not mc.trade_mode_full:
                return False, f"{signal.symbol} not tradeable (trade_mode_full={mc.trade_mode_full})"
            if mc.spread_pct > self.max_spread_pct:
                return False, f"spread {mc.spread_pct:.3%} exceeds {self.max_spread_pct:.3%}"
            halt_reason = self._market_circuit_breaker(mc)
            if halt_reason:
                return False, f"market circuit breaker: {halt_reason}"

        # Block duplicate orders (same symbol + direction within N seconds).
        if signal.timestamp is not None:
            ts = pd.Timestamp(signal.timestamp)
            for sym, direction, ots in state.recent_orders:
                if sym == signal.symbol and direction == signal.direction:
                    delta = abs((ts - pd.Timestamp(ots)).total_seconds())
                    if delta < self.duplicate_window_seconds:
                        return False, f"duplicate order within {delta:.0f}s (< {self.duplicate_window_seconds:.0f}s)"
        return True, None

    def _market_circuit_breaker(self, mc: MarketConditions) -> Optional[str]:
        """Non-exchange 'halt' conditions specific to MT5 market microstructure."""
        if mc.spread_vs_median > 3.0:
            return f"spread {mc.spread_vs_median:.1f}x median"
        if mc.tick_stale:
            return "stale ticks"
        if not mc.session_open:
            return "session closed"
        if mc.minutes_to_boundary < 5.0:
            return f"within {mc.minutes_to_boundary:.0f}m of session boundary"
        if mc.is_rollover:
            return "23:00-01:00 rollover window"
        if mc.is_triple_swap_wed:
            return "triple-swap Wednesday"
        if mc.crypto_weekend_gap:
            return "crypto weekend gap"
        if not mc.margin_ok:
            return "order_calc_margin cross-check failed (notional/margin disagree)"
        return None

    # ===================================================================== #
    # 3-4. Position sizing
    # ===================================================================== #
    @staticmethod
    def _stop_distance(signal: Signal) -> Optional[float]:
        """Absolute distance from entry to stop, or None if the stop is invalid."""
        if signal.stop_loss is None or signal.entry_price is None:
            return None
        gap = abs(signal.entry_price - signal.stop_loss)
        if gap <= 0 or not (gap == gap):  # zero or NaN
            return None
        # For a long, the stop must sit below entry.
        if signal.direction is Direction.LONG and signal.stop_loss >= signal.entry_price:
            return None
        return gap

    def _size_exposure(self, signal: Signal, state: PortfolioState, gap: float) -> tuple[float, list[str]]:
        """Compute capital exposure fraction after per-trade and gap-risk caps."""
        mods: list[str] = []
        price = signal.entry_price

        # Risk-based size: 1% of equity at the stop distance.
        risk_units = (state.equity * self.max_risk_per_trade) / gap
        risk_frac = risk_units * price / state.equity  # == max_risk * price/gap

        # Strategy's requested capital fraction and the regime cap.
        requested = signal.position_size_pct
        regime_cap = float(signal.metadata.get("max_position_size_pct", self.max_single_position)) \
            if signal.metadata else self.max_single_position

        exposure = min(requested, risk_frac, regime_cap, self.max_single_position)
        if exposure < requested:
            mods.append(
                f"size capped to {exposure:.3f} (risk={risk_frac:.3f}, regime={regime_cap:.3f}, "
                f"single-max={self.max_single_position:.3f})"
            )

        # Gap risk: overnight positions assume a 3x stop gap-through worth <= 2% equity.
        overnight = bool(signal.metadata.get("overnight", False)) if signal.metadata else False
        if overnight:
            overnight_units = (self.overnight_gap_risk * state.equity) / (self.gap_multiplier * gap)
            overnight_frac = overnight_units * price / state.equity
            if overnight_frac < exposure:
                exposure = overnight_frac
                mods.append(f"overnight gap-risk cap -> {exposure:.3f} (3x gap <= {self.overnight_gap_risk:.0%})")
        return max(exposure, 0.0), mods

    # ===================================================================== #
    # 5. Correlation
    # ===================================================================== #
    def _correlation_factor(self, signal: Signal, state: PortfolioState) -> tuple[float, Optional[str]]:
        """Return a size multiplier (or 0.0 = reject) from correlation to open books."""
        worst = 0.0
        worst_sym = None
        for pos in state.positions:
            if pos.symbol == signal.symbol:
                continue
            c = abs(self._lookup_corr(state, signal.symbol, pos.symbol))
            if c > worst:
                worst, worst_sym = c, pos.symbol
        if worst >= self.correlation_reject:
            return 0.0, f"correlation {worst:.2f} with {worst_sym} >= {self.correlation_reject:.2f}: reject"
        if worst >= self.correlation_reduce:
            return 0.5, f"correlation {worst:.2f} with {worst_sym} >= {self.correlation_reduce:.2f}: size halved"
        return 1.0, None

    @staticmethod
    def _lookup_corr(state: PortfolioState, a: str, b: str) -> float:
        return state.correlations.get((a, b), state.correlations.get((b, a), 0.0))

    # ===================================================================== #
    # 6. Portfolio limits
    # ===================================================================== #
    def _check_counts(self, signal: Signal, state: PortfolioState) -> tuple[bool, Optional[str]]:
        """Concurrency and daily-trade-count gates."""
        held = {p.symbol for p in state.positions}
        if signal.symbol not in held and len(held) >= self.max_concurrent:
            return False, f"max concurrent positions reached ({self.max_concurrent})"
        if state.trades_today >= self.max_daily_trades:
            return False, f"max daily trades reached ({self.max_daily_trades})"
        return True, None

    def _apply_portfolio_caps(
        self, signal: Signal, state: PortfolioState, exposure: float
    ) -> tuple[float, list[str], Optional[str]]:
        """Shrink exposure to fit total (80%) and sector (30%) capital limits."""
        mods: list[str] = []
        current_total = sum(abs(p.size_pct) for p in state.positions if p.symbol != signal.symbol)
        available_total = self.max_exposure - current_total
        if exposure > available_total:
            mods.append(f"total-exposure cap: {exposure:.3f} -> {max(available_total, 0):.3f} (80% limit)")
            exposure = max(available_total, 0.0)
            if exposure <= 0:
                return 0.0, mods, "total exposure would exceed 80%"

        sector = signal.metadata.get("sector") if signal.metadata else None
        if sector is not None:
            current_sector = sum(abs(p.size_pct) for p in state.positions
                                 if p.sector == sector and p.symbol != signal.symbol)
            available_sector = self.max_correlated_exposure - current_sector
            if exposure > available_sector:
                mods.append(f"sector '{sector}' cap: -> {max(available_sector, 0):.3f} (30% limit)")
                exposure = max(available_sector, 0.0)
                if exposure <= 0:
                    return 0.0, mods, f"sector '{sector}' exposure would exceed 30%"
        return exposure, mods, None

    # ===================================================================== #
    # 7. Leverage governors
    # ===================================================================== #
    def _resolve_leverage(self, signal: Signal, state: PortfolioState, exposure: float) -> tuple[float, list[str]]:
        """Determine allowed leverage, forcing 1.0x under any risk-off condition."""
        mods: list[str] = []
        leverage = min(signal.leverage, self.max_leverage)

        reasons = []
        if state.regime_uncertain:
            reasons.append("regime uncertain")
        if self.circuit_breaker._daily_halted or self.circuit_breaker._weekly_halted:
            reasons.append("circuit breaker active")
        if state.flicker_rate > int(self.config.get("flicker_threshold", 4)):
            reasons.append(f"high flicker rate ({state.flicker_rate})")
        if state.margin_level < self.margin_level_floor:
            reasons.append(f"margin level {state.margin_level*100:.0f}% < {self.margin_level_floor*100:.0f}%")

        clusters, max_ccy = self._currency_clusters(state, signal, exposure, leverage)
        if clusters >= self.leverage_downgrade_clusters:
            reasons.append(f"{clusters} correlated currency clusters open")
        if max_ccy > self.max_currency_exposure:
            reasons.append(f"single-currency net exposure {max_ccy:.2f}x > {self.max_currency_exposure:.2f}x")

        if leverage > 1.0 and reasons:
            leverage = 1.0
            mods.append("leverage forced to 1.0x: " + "; ".join(reasons))
        return leverage, mods

    def _enforce_leverage_cap(
        self, signal: Signal, state: PortfolioState, exposure: float, leverage: float
    ) -> tuple[float, list[str]]:
        """Hard pre-trade assertion: vol-normalized portfolio leverage <= max_leverage."""
        mods: list[str] = []
        current = self._portfolio_notional(state)  # vol-normalized, netted by symbol
        ann_vol = float(signal.metadata.get("ann_vol", self.vol_reference)) if signal.metadata else self.vol_reference
        proposed_vol_factor = ann_vol / self.vol_reference
        proposed = exposure * leverage * proposed_vol_factor
        total = current + proposed
        if total <= self.max_leverage:
            return exposure, mods

        # Reduce the new position to fit the hard cap.
        allowed = max(self.max_leverage - current, 0.0)
        new_exposure = allowed / (leverage * proposed_vol_factor) if leverage > 0 else 0.0
        mods.append(
            f"leverage cap: notional {total:.2f}x > {self.max_leverage:.2f}x -> "
            f"exposure {exposure:.3f} -> {new_exposure:.3f}"
        )
        # Hard assertion — this is the only real backstop; never exceed it.
        assert current + new_exposure * leverage * proposed_vol_factor <= self.max_leverage + 1e-9
        return max(new_exposure, 0.0), mods

    # -- leverage helpers -----------------------------------------------------
    def _portfolio_notional(self, state: PortfolioState) -> float:
        """Vol-normalized gross notional / equity, netted by symbol (hedging mode)."""
        net_by_symbol: dict[str, float] = {}
        vol_by_symbol: dict[str, float] = {}
        for p in state.positions:
            net_by_symbol[p.symbol] = net_by_symbol.get(p.symbol, 0.0) + p.signed_size * p.leverage
            vol_by_symbol[p.symbol] = p.ann_vol or self.vol_reference
        gross = 0.0
        for sym, net in net_by_symbol.items():
            vol_factor = vol_by_symbol[sym] / self.vol_reference
            gross += abs(net) * vol_factor
        return gross

    def _currency_clusters(
        self, state: PortfolioState, signal: Signal, exposure: float, leverage: float
    ) -> tuple[int, float]:
        """Count net-nonzero currency bets and the largest single-currency exposure.

        Currencies are netted across pairs (long EURUSD + long GBPUSD + short USDJPY
        is one short-USD bet), so tickets are not counted directly.
        """
        ccy: dict[str, float] = {}

        def add(symbol: str, signed_notional: float) -> None:
            base, quote = self._split_currencies(symbol)
            ccy[base] = ccy.get(base, 0.0) + signed_notional
            if quote:
                ccy[quote] = ccy.get(quote, 0.0) - signed_notional

        for p in state.positions:
            add(p.symbol, p.signed_size * p.leverage)
        add(signal.symbol, (exposure * leverage) * (1 if signal.direction is Direction.LONG else -1))

        clusters = sum(1 for v in ccy.values() if abs(v) > 1e-6)
        max_ccy = max((abs(v) for v in ccy.values()), default=0.0)
        return clusters, max_ccy

    @staticmethod
    def _split_currencies(symbol: str) -> tuple[str, Optional[str]]:
        """Split an instrument into (base, quote) currencies for netting."""
        if symbol in INDEX_SYMBOLS:
            return symbol, "USD"
        if len(symbol) == 6 and symbol.isalpha():
            return symbol[:3], symbol[3:]
        return symbol, None

    # ===================================================================== #
    # Helpers & convenience API
    # ===================================================================== #
    def _reject(self, reason: str, mods: list[str]) -> RiskDecision:
        logger.warning("REJECTED: %s", reason)
        return RiskDecision(False, None, reason, mods, RiskAction.REDUCE, False)

    def notional_usd(self, symbol: str, lots: float, price: float, usd_rate: float = 1.0) -> float:
        """Notional exposure in USD: ``lots * contract_size * price * usd_rate``.

        Contract size is looked up per symbol (FX defaults to a 100k standard lot);
        never assume 1.0 — one lot of XAUUSD is 100 oz (~$435k at $4,350).
        """
        contract = CONTRACT_SIZES.get(symbol, DEFAULT_FX_CONTRACT)
        return lots * contract * price * usd_rate

    def evaluate_drawdown(self, state: PortfolioState) -> RiskAction:
        """Convenience: evaluate only the drawdown circuit breakers."""
        return self.circuit_breaker.check(state).action

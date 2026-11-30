"""Walk-forward **allocation** backtester.

This backtester does NOT track individual trade entries and exits. Each bar it
sets a *target portfolio allocation* from the detected volatility regime and
rebalances only when the target drifts meaningfully from the held allocation —
the way real systematic allocation strategies operate.

Walk-forward loop (per fold):
    1. Fit the HMM on the in-sample (IS) window (BIC model selection).
    2. Build the vol-ranked strategy orchestrator from the model's regime_infos.
    3. Walk the out-of-sample (OOS) window bar by bar, strictly causally:
         * filtered (forward-algorithm) regime inference — no look-ahead,
         * strategy target allocation from the regime's volatility rank,
         * rebalance when |target - current| > threshold, with a 1-bar fill delay
           and slippage,
         * mark to market: ``equity = cash + shares * price``.
    4. Record per-bar equity + regime, and a "trade" on each rebalance.

Allocation math (exact):
    equity        = cash + shares * price
    target_shares = int(equity * target_allocation / price)
    delta         = target_shares - current_shares
    cash         -= delta * fill_price
    shares        = target_shares

When leverage > 1.0 the effective ``target_allocation`` exceeds 1.0, so
``target_shares * price > equity`` and ``cash`` goes negative — that is margin,
and ``equity = cash + shares * price`` remains correct because share value
exceeds the margin debt.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from core.hmm_engine import HMMEngine
from core.regime_strategies import StrategyOrchestrator
from data.feature_engineering import build_features

logger = logging.getLogger("regime_trader.backtest")


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class WalkForwardFold:
    """One walk-forward fold (timestamps are inclusive-start, exclusive-end)."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_regimes: Optional[int] = None
    selected_bic: Optional[float] = None


@dataclass
class BacktestResult:
    """Aggregate output of an allocation backtest.

    Attributes:
        equity_curve: Mark-to-market equity per OOS bar.
        returns: Bar-over-bar equity returns.
        trades: Rebalance ledger with per-segment P&L attribution.
        regime_history: Per-bar regime id/name/confidence/allocation/equity.
        prices: Close prices aligned to ``equity_curve`` (for benchmarks).
        folds: Walk-forward folds evaluated.
        initial_capital: Starting equity.
        symbol: Instrument backtested.
        config: The backtest config used.
    """

    equity_curve: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    regime_history: pd.DataFrame
    prices: pd.Series
    folds: list[WalkForwardFold] = field(default_factory=list)
    initial_capital: float = 100000.0
    symbol: str = "ASSET"
    config: dict = field(default_factory=dict)

    @property
    def regimes(self) -> pd.Series:
        """Per-bar regime label series (backward-compatible accessor)."""
        return self.regime_history["regime_name"]


def _col(bars: pd.DataFrame, name: str) -> pd.Series:
    """Case-insensitive OHLCV column accessor."""
    lower = {c.lower(): c for c in bars.columns}
    if name in lower:
        return bars[lower[name]].astype(float)
    raise KeyError(f"bars missing '{name}' column (have {list(bars.columns)})")


# --------------------------------------------------------------------------- #
# Backtester
# --------------------------------------------------------------------------- #
class Backtester:
    """Walk-forward allocation backtester for the regime strategy."""

    def __init__(
        self,
        config: dict,
        hmm_config: Optional[dict] = None,
        strategy_config: Optional[dict] = None,
    ) -> None:
        """Initialize the backtester.

        Args:
            config: Parsed ``backtest`` settings (slippage_pct, initial_capital,
                train_window, test_window, step_size, risk_free_rate,
                rebalance_threshold, commission).
            hmm_config: Parsed ``hmm`` settings (per-window model). ``min_train_bars``
                is capped at ``train_window`` so folds can actually fit.
            strategy_config: Parsed ``strategy`` settings (allocations/leverage).
        """
        self.config = config or {}
        self.train_window: int = int(self.config.get("train_window", 252))
        self.test_window: int = int(self.config.get("test_window", 126))
        self.step_size: int = int(self.config.get("step_size", 126))
        self.slippage_pct: float = float(self.config.get("slippage_pct", 0.0005))
        self.commission: float = float(self.config.get("commission", 0.0))
        self.initial_capital: float = float(self.config.get("initial_capital", 100000.0))
        self.rebalance_threshold: float = float(self.config.get("rebalance_threshold", 0.10))
        self.risk_free_rate: float = float(self.config.get("risk_free_rate", 0.045))

        self.hmm_config = dict(hmm_config or {})
        # A fold can only train on train_window bars — don't let the engine reject it.
        self.hmm_config["min_train_bars"] = min(
            int(self.hmm_config.get("min_train_bars", self.train_window)), self.train_window
        )
        self.strategy_config = dict(strategy_config or {})
        self.min_confidence: float = float(self.hmm_config.get("min_confidence", 0.55))

    # ===================================================================== #
    # Fold construction
    # ===================================================================== #
    def make_folds(self, index: pd.DatetimeIndex) -> list[WalkForwardFold]:
        """Construct rolling walk-forward folds over a data index.

        IS = ``train_window`` bars, OOS = ``test_window`` bars, advancing by
        ``step_size`` bars. The final OOS window is truncated to the data end.
        """
        n = len(index)
        folds: list[WalkForwardFold] = []
        start = 0
        while start + self.train_window < n:
            is_start = start
            is_end = start + self.train_window
            oos_start = is_end
            oos_end = min(oos_start + self.test_window, n)
            if oos_end <= oos_start:
                break
            folds.append(
                WalkForwardFold(
                    train_start=index[is_start],
                    train_end=index[is_end - 1],
                    test_start=index[oos_start],
                    test_end=index[oos_end - 1],
                )
            )
            start += self.step_size
        return folds

    # ===================================================================== #
    # Main run
    # ===================================================================== #
    def run(
        self,
        prices: pd.DataFrame,
        features: Optional[pd.DataFrame] = None,
        symbol: str = "ASSET",
        strategy_assignment_shuffle: Optional[int] = None,
    ) -> BacktestResult:
        """Run the walk-forward allocation backtest on a single instrument.

        Args:
            prices: OHLCV frame (case-insensitive columns) indexed by timestamp.
            features: Optional precomputed causal feature matrix; built from
                ``prices`` if omitted.
            symbol: Instrument label (for reporting).
            strategy_assignment_shuffle: If set, seed for permuting the
                regime→strategy assignment each fold — used by stress testing to
                simulate regime misclassification. Leave None for a normal run.

        Returns:
            A :class:`BacktestResult`.
        """
        if features is None:
            features = build_features(prices, dropna=True)
        # Align OHLCV to the (warm-up-trimmed) feature index.
        common = features.index.intersection(prices.index)
        features = features.loc[common]
        ohlcv = prices.loc[common]

        open_ = _col(ohlcv, "open").to_numpy()
        close = _col(ohlcv, "close").to_numpy()
        index = features.index
        n = len(features)

        folds_meta = self.make_folds(index)
        if not folds_meta:
            raise ValueError(
                f"Not enough data: need > {self.train_window} bars after warm-up, got {n}."
            )

        cash = self.initial_capital
        shares = 0
        scheduled: Optional[dict] = None  # rebalance decided at prev bar (1-bar fill delay)

        eq_index: list[pd.Timestamp] = []
        eq_values: list[float] = []
        regime_rows: list[dict] = []
        trades: list[dict] = []
        result_folds: list[WalkForwardFold] = []

        # Iterate integer windows (mirrors make_folds).
        start = 0
        while start + self.train_window < n:
            is_slice = slice(start, start + self.train_window)
            oos_start = start + self.train_window
            oos_end = min(oos_start + self.test_window, n)
            if oos_end <= oos_start:
                break

            is_feats = features.iloc[is_slice]
            engine = HMMEngine(self.hmm_config).fit(is_feats)
            orch = StrategyOrchestrator(self.strategy_config, engine.regime_info, self.min_confidence)
            if strategy_assignment_shuffle is not None:
                self._shuffle_assignment(orch, engine, start ^ strategy_assignment_shuffle)

            result_folds.append(
                WalkForwardFold(
                    train_start=index[start],
                    train_end=index[oos_start - 1],
                    test_start=index[oos_start],
                    test_end=index[oos_end - 1],
                    n_regimes=engine.n_regimes,
                    selected_bic=engine.selection_report.selected_bic if engine.selection_report else None,
                )
            )

            # Warm the filter + stability tracker over the IS window.
            engine.reset_live_filter()
            engine._reset_stability_state()
            for x in is_feats.to_numpy(dtype=float):
                p = engine.filtered_step(x)
                engine.observe(int(np.argmax(p)), p, None)

            # Walk the OOS window bar by bar.
            for i in range(oos_start, oos_end):
                x = features.iloc[i].to_numpy(dtype=float)
                p = engine.filtered_step(x)
                rs = engine.observe(int(np.argmax(p)), p, index[i])
                flickering = engine.is_flickering()

                price_open = float(open_[i])
                price_close = float(close[i])

                # (1) Execute the rebalance scheduled at the previous bar.
                executed_trade: Optional[dict] = None
                if scheduled is not None:
                    equity_open = cash + shares * price_open
                    target_shares = int(equity_open * scheduled["target"] / price_open)
                    delta = target_shares - shares
                    if delta != 0:
                        fill_price = self._apply_slippage(price_open, delta)
                        cash -= delta * fill_price
                        cash -= abs(delta) * self.commission
                        prev_shares = shares
                        shares = target_shares
                        executed_trade = {
                            "timestamp": index[i],
                            "price": price_open,
                            "fill_price": fill_price,
                            "prev_shares": prev_shares,
                            "shares": shares,
                            "delta_shares": delta,
                            "target_alloc": scheduled["target"],
                            "prev_alloc": scheduled["from_alloc"],
                            "regime_id": scheduled["regime_id"],
                            "regime_name": scheduled["regime_name"],
                            "confidence": scheduled["confidence"],
                        }
                    scheduled = None

                # (2) Mark to market at the close.
                equity = cash + shares * price_close
                current_alloc = (shares * price_close) / equity if equity != 0 else 0.0
                eq_index.append(index[i])
                eq_values.append(equity)
                if executed_trade is not None:
                    executed_trade["equity_after"] = equity
                    trades.append(executed_trade)

                regime_rows.append(
                    {
                        "timestamp": index[i],
                        "regime_id": int(rs.state_id),
                        "regime_name": rs.label,
                        "confidence": float(rs.probability),
                        "is_confirmed": bool(rs.is_confirmed),
                        "is_flickering": bool(flickering),
                        "allocation": current_alloc,
                        "equity": equity,
                    }
                )

                # (3) Decide the target for the NEXT bar (1-bar fill delay).
                target = self._target_allocation(orch, engine, symbol, ohlcv.iloc[: i + 1], rs, flickering)
                if target is not None and abs(target - current_alloc) > self.rebalance_threshold:
                    scheduled = {
                        "target": target,
                        "from_alloc": current_alloc,
                        "regime_id": int(rs.state_id),
                        "regime_name": rs.label,
                        "confidence": float(rs.probability),
                    }

            start += self.step_size

        equity_curve = pd.Series(eq_values, index=pd.DatetimeIndex(eq_index), name="equity")
        returns = equity_curve.pct_change().fillna(0.0).rename("returns")
        regime_history = pd.DataFrame(regime_rows).set_index("timestamp")
        trade_df = self._finalize_trades(trades, equity_curve)
        prices_aligned = _col(ohlcv, "close").reindex(equity_curve.index)

        logger.info(
            "Backtest complete: %d folds, %d OOS bars, %d rebalances, final equity %.2f",
            len(result_folds), len(equity_curve), len(trade_df), equity_curve.iloc[-1] if len(equity_curve) else 0.0,
        )

        return BacktestResult(
            equity_curve=equity_curve,
            returns=returns,
            trades=trade_df,
            regime_history=regime_history,
            prices=prices_aligned,
            folds=result_folds,
            initial_capital=self.initial_capital,
            symbol=symbol,
            config=self.config,
        )

    # ===================================================================== #
    # Helpers
    # ===================================================================== #
    def _apply_slippage(self, price: float, delta_shares: int) -> float:
        """Apply slippage against the trader: buys fill higher, sells lower."""
        sign = 1.0 if delta_shares > 0 else -1.0
        return price * (1.0 + sign * self.slippage_pct)

    def _target_allocation(
        self, orch: StrategyOrchestrator, engine: HMMEngine, symbol: str,
        bars: pd.DataFrame, rs, flickering: bool,
    ) -> Optional[float]:
        """Effective target allocation (position_size_pct * leverage) for a bar.

        Applies uncertainty sizing (halve + delever) when the regime is flickering
        or low-confidence, mirroring the live orchestrator.
        """
        strat = orch.strategy_for(rs.state_id)
        sig = strat.generate_signals(symbol, bars, rs)
        if sig is None:
            return None
        if flickering or rs.probability < orch.min_confidence:
            orch._apply_uncertainty(sig)
        return sig.position_size_pct * sig.leverage

    @staticmethod
    def _shuffle_assignment(orch: StrategyOrchestrator, engine: HMMEngine, seed: int) -> None:
        """Randomly permute regime→strategy assignment (stress: misclassification)."""
        rng = np.random.default_rng(seed & 0x7FFFFFFF)
        ids = list(orch._strategy_by_regime.keys())
        strategies = list(orch._strategy_by_regime.values())
        rng.shuffle(strategies)
        orch._strategy_by_regime = {rid: strat for rid, strat in zip(ids, strategies)}

    def _finalize_trades(self, trades: list[dict], equity_curve: pd.Series) -> pd.DataFrame:
        """Attribute per-segment P&L to each rebalance (allocation-style trades).

        Each rebalance opens a "position" held until the next rebalance; its P&L
        is the equity change over that holding segment, attributed to the regime
        that was active at the rebalance.
        """
        cols = [
            "timestamp", "price", "fill_price", "prev_shares", "shares", "delta_shares",
            "target_alloc", "prev_alloc", "regime_id", "regime_name", "confidence",
            "equity_after", "pnl", "return_pct", "holding_bars", "win",
        ]
        if not trades:
            return pd.DataFrame(columns=cols).set_index("timestamp")

        df = pd.DataFrame(trades)
        eq_index = equity_curve.index
        positions = eq_index.searchsorted(df["timestamp"].values)
        final_equity = float(equity_curve.iloc[-1])

        pnl, ret, holding, win = [], [], [], []
        for k in range(len(df)):
            start_eq = float(df.iloc[k]["equity_after"])
            if k + 1 < len(df):
                end_eq = float(df.iloc[k + 1]["equity_after"])
                hold = int(positions[k + 1] - positions[k])
            else:
                end_eq = final_equity
                hold = int(len(eq_index) - 1 - positions[k])
            seg = end_eq - start_eq
            pnl.append(seg)
            ret.append(seg / start_eq if start_eq != 0 else 0.0)
            holding.append(hold)
            win.append(seg > 0)

        df["pnl"] = pnl
        df["return_pct"] = ret
        df["holding_bars"] = holding
        df["win"] = win
        return df.set_index("timestamp")

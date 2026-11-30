"""Stress testing: crash injection, gap risk, and regime misclassification.

Perturbs historical data (or the strategy's regime mapping) and re-runs the
walk-forward backtester to probe robustness. The recurring question is the same:
*does volatility-based sizing keep drawdowns contained even under shocks or wrong
regime calls?* Because the strategy is long-only with a 0.60–1.19× allocation
band, damage should stay bounded structurally — these tests verify that.

Rich is optional; results also return as plain dicts/DataFrames.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .backtester import Backtester, BacktestResult

logger = logging.getLogger("regime_trader.stress")

try:
    from rich.console import Console
    from rich.table import Table

    _HAVE_RICH = True
except Exception:  # noqa: BLE001
    _HAVE_RICH = False


def _col(bars: pd.DataFrame, name: str) -> str:
    lower = {c.lower(): c for c in bars.columns}
    return lower[name]


def _max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough drawdown as a negative fraction."""
    running_max = equity.cummax()
    return float((equity / running_max - 1.0).min())


@dataclass
class StressScenario:
    """Definition of a single stress scenario.

    Attributes:
        name: Scenario identifier.
        shock_pct: Magnitude of the injected shock (fractional; negative = down).
        at: Positional bar index where the shock is applied.
        duration_bars: Bars the shock persists (for vol spikes).
    """

    name: str
    shock_pct: float
    at: int
    duration_bars: int = 1


class StressTester:
    """Injects synthetic shocks / mislabels regimes and re-runs the backtest."""

    def __init__(self, backtester: Backtester, circuit_breaker_dd: float = 0.10) -> None:
        """Initialize with a configured backtester.

        Args:
            backtester: The backtester used to evaluate stressed data.
            circuit_breaker_dd: Drawdown magnitude counted as a "circuit breaker
                fired" event (default 10%, matching ``risk.max_dd_from_peak``).
        """
        self.backtester = backtester
        self.circuit_breaker_dd = abs(circuit_breaker_dd)

    # ===================================================================== #
    # Single-shock injectors (return a modified COPY)
    # ===================================================================== #
    def inject_crash(self, prices: pd.DataFrame, scenario: StressScenario) -> pd.DataFrame:
        """Insert a persistent single-day gap of ``shock_pct`` at ``scenario.at``.

        The shock is a level shift applied from that bar forward, so subsequent
        returns are preserved (a realistic gap-down that does not mean-revert).
        """
        df = prices.copy()
        factor = 1.0 + scenario.shock_pct
        at = scenario.at
        cols = [_col(df, c) for c in ("open", "high", "low", "close")]
        df.iloc[at:, [df.columns.get_loc(c) for c in cols]] *= factor
        return df

    def inject_gap(self, prices: pd.DataFrame, scenario: StressScenario) -> pd.DataFrame:
        """Insert an overnight gap sized to ``shock_pct`` (already ATR-scaled)."""
        return self.inject_crash(prices, scenario)

    def inject_vol_spike(self, prices: pd.DataFrame, scenario: StressScenario) -> pd.DataFrame:
        """Amplify bar-to-bar deviations by ``1+|shock_pct|`` over ``duration_bars``."""
        df = prices.copy()
        close_c = _col(df, "close")
        seg = slice(scenario.at, scenario.at + scenario.duration_bars)
        close = df[close_c]
        rets = np.log(close / close.shift(1))
        amp = 1.0 + abs(scenario.shock_pct)
        rets.iloc[seg] *= amp
        new_close = close.iloc[0] * np.exp(rets.fillna(0.0).cumsum())
        scale = (new_close / close).to_numpy()
        for c in ("open", "high", "low", "close"):
            col = _col(df, c)
            df[col] = df[col].to_numpy() * scale
        return df

    def run_scenario(self, prices: pd.DataFrame, scenario: StressScenario) -> BacktestResult:
        """Apply a scenario and run the backtest on the stressed data."""
        if "vol" in scenario.name.lower():
            stressed = self.inject_vol_spike(prices, scenario)
        else:
            stressed = self.inject_crash(prices, scenario)
        return self.backtester.run(stressed)

    # ===================================================================== #
    # a. Crash-injection Monte Carlo
    # ===================================================================== #
    def crash_injection(
        self, prices: pd.DataFrame, n_sims: int = 100, n_crashes: int = 10,
        mag_range: tuple[float, float] = (-0.15, -0.05), seed: int = 0,
    ) -> dict:
        """Monte-Carlo crash injection.

        Inserts ``n_crashes`` single-day gaps of -5%..-15% at random points, over
        ``n_sims`` simulations.

        Returns:
            dict with mean max loss, worst-case max loss, and fraction of sims in
            which the drawdown circuit breaker fired.
        """
        rng = np.random.default_rng(seed)
        n = len(prices)
        max_losses = []
        breaker_fired = 0
        for _ in range(n_sims):
            stressed = prices.copy()
            points = rng.choice(np.arange(50, n), size=min(n_crashes, n - 50), replace=False)
            for at in points:
                mag = float(rng.uniform(mag_range[0], mag_range[1]))
                stressed = self.inject_crash(stressed, StressScenario("crash", mag, int(at)))
            dd = _max_drawdown(self.backtester.run(stressed).equity_curve)
            max_losses.append(dd)
            if abs(dd) >= self.circuit_breaker_dd:
                breaker_fired += 1
        arr = np.array(max_losses)
        result = {
            "test": "crash_injection",
            "n_sims": n_sims,
            "n_crashes": n_crashes,
            "mean_max_loss": float(arr.mean()),
            "worst_case_loss": float(arr.min()),
            "pct_circuit_breaker_fired": float(breaker_fired / n_sims),
        }
        logger.info("Crash MC: mean_dd=%.2f%% worst=%.2f%% breaker=%.0f%%",
                    result["mean_max_loss"] * 100, result["worst_case_loss"] * 100,
                    result["pct_circuit_breaker_fired"] * 100)
        return result

    # ===================================================================== #
    # b. Gap-risk test (expected vs actual)
    # ===================================================================== #
    def gap_risk(
        self, prices: pd.DataFrame, n_sims: int = 100, atr_mult_range: tuple[float, float] = (2.0, 5.0),
        atr_period: int = 14, seed: int = 0,
    ) -> dict:
        """Insert overnight gaps of 2–5× ATR at random points; compare loss to model.

        Expected loss is modelled as ``held_allocation * gap_pct`` (a single-name
        gap moves equity by roughly the invested fraction times the gap). Actual
        loss is the realized single-bar equity drop from the backtest.
        """
        rng = np.random.default_rng(seed)
        close_c = _col(prices, "close")
        high_c, low_c = _col(prices, "high"), _col(prices, "low")
        tr = pd.concat([
            prices[high_c] - prices[low_c],
            (prices[high_c] - prices[close_c].shift()).abs(),
            (prices[low_c] - prices[close_c].shift()).abs(),
        ], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / atr_period, adjust=False).mean()
        n = len(prices)

        expected, actual = [], []
        for _ in range(n_sims):
            at = int(rng.integers(60, n))
            mult = float(rng.uniform(*atr_mult_range))
            gap_pct = -mult * float(atr.iloc[at]) / float(prices[close_c].iloc[at])
            stressed = self.inject_crash(prices, StressScenario("gap", gap_pct, at))
            res = self.backtester.run(stressed)
            eq = res.equity_curve
            # Held allocation just before the gap (from regime history), for the model.
            rh = res.regime_history
            near = rh.index.searchsorted(prices.index[at])
            held = float(rh["allocation"].iloc[min(near, len(rh) - 1)]) if len(rh) else 1.0
            expected.append(held * gap_pct)
            worst_bar = float(eq.pct_change().min()) if len(eq) > 1 else 0.0
            actual.append(worst_bar)
        result = {
            "test": "gap_risk",
            "n_sims": n_sims,
            "expected_loss_mean": float(np.mean(expected)),
            "actual_loss_mean": float(np.mean(actual)),
            "actual_worst": float(np.min(actual)),
        }
        logger.info("Gap risk: expected=%.2f%% actual=%.2f%%",
                    result["expected_loss_mean"] * 100, result["actual_loss_mean"] * 100)
        return result

    # ===================================================================== #
    # c. Regime misclassification
    # ===================================================================== #
    def regime_misclassification(
        self, prices: pd.DataFrame, n_sims: int = 20, catastrophic_dd: float = 0.50, seed: int = 0,
    ) -> dict:
        """Shuffle the regime→strategy assignment and verify damage stays bounded.

        If the system blows up when regimes are mislabeled, risk management is not
        independent enough. Because the strategy is long-only within a 0.60–1.19×
        band, drawdowns should remain well short of ``catastrophic_dd``.
        """
        rng = np.random.default_rng(seed)
        baseline_dd = _max_drawdown(self.backtester.run(prices).equity_curve)
        dds = []
        for _ in range(n_sims):
            s = int(rng.integers(0, 2**31 - 1))
            dd = _max_drawdown(self.backtester.run(prices, strategy_assignment_shuffle=s).equity_curve)
            dds.append(dd)
        arr = np.array(dds)
        contained = bool(arr.min() > -abs(catastrophic_dd))
        result = {
            "test": "regime_misclassification",
            "n_sims": n_sims,
            "baseline_max_dd": float(baseline_dd),
            "shuffled_mean_dd": float(arr.mean()),
            "shuffled_worst_dd": float(arr.min()),
            "catastrophic_threshold": -abs(catastrophic_dd),
            "contained": contained,
        }
        logger.info("Regime misclassification: baseline_dd=%.2f%% shuffled_worst=%.2f%% contained=%s",
                    baseline_dd * 100, result["shuffled_worst_dd"] * 100, contained)
        return result

    # ===================================================================== #
    # Suite + rendering
    # ===================================================================== #
    def run_all(self, prices: pd.DataFrame, n_sims: int = 100) -> dict:
        """Run all three stress tests and return a combined dict."""
        return {
            "crash_injection": self.crash_injection(prices, n_sims=n_sims),
            "gap_risk": self.gap_risk(prices, n_sims=n_sims),
            "regime_misclassification": self.regime_misclassification(prices, n_sims=max(10, n_sims // 5)),
        }

    def print_results(self, results: dict) -> None:
        """Render stress-test results to the terminal."""
        rows = []
        c = results.get("crash_injection", {})
        rows.append(("Crash — mean max loss", f"{c.get('mean_max_loss', 0):.2%}"))
        rows.append(("Crash — worst case", f"{c.get('worst_case_loss', 0):.2%}"))
        rows.append(("Crash — circuit breaker fired", f"{c.get('pct_circuit_breaker_fired', 0):.0%}"))
        g = results.get("gap_risk", {})
        rows.append(("Gap — expected loss", f"{g.get('expected_loss_mean', 0):.2%}"))
        rows.append(("Gap — actual loss", f"{g.get('actual_loss_mean', 0):.2%}"))
        rows.append(("Gap — actual worst", f"{g.get('actual_worst', 0):.2%}"))
        m = results.get("regime_misclassification", {})
        rows.append(("Misclass — baseline DD", f"{m.get('baseline_max_dd', 0):.2%}"))
        rows.append(("Misclass — shuffled worst DD", f"{m.get('shuffled_worst_dd', 0):.2%}"))
        rows.append(("Misclass — damage contained", str(m.get("contained", False))))

        if _HAVE_RICH:
            console = Console()
            table = Table(title="Stress Test Results", show_header=False)
            table.add_column("Test", style="magenta")
            table.add_column("Result", style="white")
            for k, v in rows:
                table.add_row(k, v)
            console.print(table)
        else:
            print("\n=== Stress Test Results ===")
            width = max(len(k) for k, _ in rows)
            for k, v in rows:
                print(f"  {k:<{width}} : {v}")

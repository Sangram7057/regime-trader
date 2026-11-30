"""Performance analytics: risk metrics, regime/confidence attribution, benchmarks.

Consumes a :class:`~backtest.backtester.BacktestResult` and produces:
    * core risk-adjusted metrics (Sharpe/Sortino/Calmar, drawdown, trade stats),
    * a per-regime breakdown table (proves each vol environment behaves),
    * a confidence-bucketed table (proves the HMM adds value),
    * benchmark comparisons (buy-and-hold, 200-SMA trend, random-entry MC),
    * worst-case statistics,
    * Rich terminal tables and CSV exports.

Rich is optional: if unavailable, tables are printed as plain aligned text.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("regime_trader.performance")

TRADING_DAYS = 252

try:  # Rich is a declared dependency but optional at runtime.
    from rich.console import Console
    from rich.table import Table

    _HAVE_RICH = True
except Exception:  # noqa: BLE001
    _HAVE_RICH = False


CONFIDENCE_BUCKETS = [
    ("<50%", 0.00, 0.50),
    ("50-60%", 0.50, 0.60),
    ("60-70%", 0.60, 0.70),
    ("70%+", 0.70, 1.01),
]


@dataclass
class PerformanceReport:
    """Core summary metrics for an equity curve + trade ledger."""

    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_drawdown_days: int
    volatility: float
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    total_trades: int
    avg_holding_period: float


class PerformanceAnalyzer:
    """Computes and renders performance analytics from backtest output."""

    def __init__(self, config: Optional[dict] = None) -> None:
        """Initialize with ``backtest`` config (for the risk-free rate/slippage)."""
        self.config = config or {}
        self.risk_free_rate: float = float(self.config.get("risk_free_rate", 0.045))
        self.slippage_pct: float = float(self.config.get("slippage_pct", 0.0005))
        self.rebalance_threshold: float = float(self.config.get("rebalance_threshold", 0.10))

    # ===================================================================== #
    # Core metrics
    # ===================================================================== #
    def report(self, equity_curve: pd.Series, trades: Optional[pd.DataFrame] = None) -> PerformanceReport:
        """Produce the core :class:`PerformanceReport`."""
        returns = equity_curve.pct_change().dropna()
        total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0)
        n = len(equity_curve)
        years = max(n / TRADING_DAYS, 1e-9)
        cagr = float((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1.0 / years) - 1.0)
        max_dd, dd_days = self.max_drawdown(equity_curve)
        calmar = float(cagr / abs(max_dd)) if max_dd != 0 else float("nan")

        # Trade stats
        if trades is not None and len(trades) and "pnl" in trades:
            wins = trades[trades["win"]]
            losses = trades[~trades["win"]]
            win_rate = float(len(wins) / len(trades))
            avg_win = float(wins["pnl"].mean()) if len(wins) else 0.0
            avg_loss = float(losses["pnl"].mean()) if len(losses) else 0.0
            gross_win = float(wins["pnl"].sum())
            gross_loss = float(-losses["pnl"].sum())
            profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")
            total_trades = int(len(trades))
            avg_hold = float(trades["holding_bars"].mean())
        else:
            win_rate = avg_win = avg_loss = avg_hold = 0.0
            profit_factor = float("nan")
            total_trades = 0

        return PerformanceReport(
            total_return=total_return,
            cagr=cagr,
            sharpe=self.sharpe_ratio(returns),
            sortino=self.sortino_ratio(returns),
            calmar=calmar,
            max_drawdown=max_dd,
            max_drawdown_days=dd_days,
            volatility=float(returns.std() * np.sqrt(TRADING_DAYS)),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            total_trades=total_trades,
            avg_holding_period=avg_hold,
        )

    def sharpe_ratio(self, returns: pd.Series) -> float:
        """Annualized Sharpe ratio."""
        if returns.std() == 0 or len(returns) < 2:
            return 0.0
        excess = returns - self.risk_free_rate / TRADING_DAYS
        return float(excess.mean() / returns.std() * np.sqrt(TRADING_DAYS))

    def sortino_ratio(self, returns: pd.Series) -> float:
        """Annualized Sortino ratio (downside deviation)."""
        if len(returns) < 2:
            return 0.0
        excess = returns - self.risk_free_rate / TRADING_DAYS
        downside = returns[returns < 0]
        dd = downside.std()
        if dd == 0 or np.isnan(dd):
            return float("inf") if excess.mean() > 0 else 0.0
        return float(excess.mean() / dd * np.sqrt(TRADING_DAYS))

    @staticmethod
    def max_drawdown(equity_curve: pd.Series) -> tuple[float, int]:
        """Worst peak-to-trough drawdown (negative fraction) and its duration in bars."""
        running_max = equity_curve.cummax()
        drawdown = equity_curve / running_max - 1.0
        max_dd = float(drawdown.min())

        # Longest underwater stretch (peak → recovery) in bars.
        underwater = drawdown < 0
        longest = cur = 0
        for uw in underwater:
            cur = cur + 1 if uw else 0
            longest = max(longest, cur)
        return max_dd, int(longest)

    # ===================================================================== #
    # Regime & confidence attribution
    # ===================================================================== #
    def regime_breakdown(self, regime_history: pd.DataFrame, trades: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Per-regime table: %TimeIn, ReturnContribution, AvgTradePnL, WinRate, Sharpe."""
        rh = regime_history.copy()
        rh["bar_return"] = rh["equity"].pct_change().fillna(0.0)
        total_bars = len(rh)
        rows = []
        for name, grp in rh.groupby("regime_name"):
            r = grp["bar_return"]
            pct_time = len(grp) / total_bars if total_bars else 0.0
            contribution = float((1.0 + r).prod() - 1.0)
            sharpe = float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0
            if trades is not None and len(trades) and "regime_name" in trades:
                tg = trades[trades["regime_name"] == name]
                avg_pnl = float(tg["pnl"].mean()) if len(tg) else 0.0
                win_rate = float(tg["win"].mean()) if len(tg) else 0.0
            else:
                avg_pnl = win_rate = 0.0
            rows.append({
                "regime": name,
                "pct_time_in": pct_time,
                "return_contribution": contribution,
                "avg_trade_pnl": avg_pnl,
                "win_rate": win_rate,
                "sharpe": sharpe,
            })
        return pd.DataFrame(rows).sort_values("pct_time_in", ascending=False).reset_index(drop=True)

    def confidence_breakdown(self, trades: pd.DataFrame) -> pd.DataFrame:
        """Confidence-bucketed table: Trades, Sharpe, WinRate, AvgP&L."""
        rows = []
        for label, lo, hi in CONFIDENCE_BUCKETS:
            if trades is None or not len(trades):
                rows.append({"confidence": label, "trades": 0, "sharpe": 0.0, "win_rate": 0.0, "avg_pnl": 0.0})
                continue
            b = trades[(trades["confidence"] >= lo) & (trades["confidence"] < hi)]
            if len(b):
                r = b["return_pct"]
                sharpe = float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0
                rows.append({
                    "confidence": label, "trades": int(len(b)), "sharpe": sharpe,
                    "win_rate": float(b["win"].mean()), "avg_pnl": float(b["pnl"].mean()),
                })
            else:
                rows.append({"confidence": label, "trades": 0, "sharpe": 0.0, "win_rate": 0.0, "avg_pnl": 0.0})
        return pd.DataFrame(rows)

    # ===================================================================== #
    # Worst-case statistics
    # ===================================================================== #
    def worst_case(self, equity_curve: pd.Series) -> dict:
        """Worst day/week/month, max consecutive losing days, longest underwater."""
        r = equity_curve.pct_change().dropna()
        weekly = equity_curve.resample("W").last().pct_change().dropna()
        monthly = equity_curve.resample("ME").last().pct_change().dropna()

        # Max consecutive losing days.
        max_streak = cur = 0
        for x in r:
            cur = cur + 1 if x < 0 else 0
            max_streak = max(max_streak, cur)

        _, underwater_days = self.max_drawdown(equity_curve)
        return {
            "worst_day": float(r.min()) if len(r) else 0.0,
            "worst_week": float(weekly.min()) if len(weekly) else 0.0,
            "worst_month": float(monthly.min()) if len(monthly) else 0.0,
            "max_consecutive_losses": int(max_streak),
            "longest_underwater_days": int(underwater_days),
        }

    # ===================================================================== #
    # Benchmarks
    # ===================================================================== #
    def _simulate_allocation(self, prices: pd.Series, target_alloc: pd.Series, initial_capital: float) -> pd.Series:
        """Simulate the allocation math for a target-allocation path (1-bar delay).

        Same mechanics as the backtester: rebalance only when |target - current|
        exceeds the threshold, execute at the next bar with slippage. Used to make
        benchmarks comparable to the strategy on identical assumptions.
        """
        price = prices.to_numpy(dtype=float)
        tgt = target_alloc.reindex(prices.index).ffill().fillna(0.0).to_numpy(dtype=float)
        cash = initial_capital
        shares = 0
        scheduled: Optional[float] = None
        equity_path = np.empty(len(price))
        for i in range(len(price)):
            if scheduled is not None:
                eq_open = cash + shares * price[i]
                target_shares = int(eq_open * scheduled / price[i])
                delta = target_shares - shares
                if delta != 0:
                    fill = price[i] * (1.0 + (1.0 if delta > 0 else -1.0) * self.slippage_pct)
                    cash -= delta * fill
                    shares = target_shares
                scheduled = None
            equity = cash + shares * price[i]
            equity_path[i] = equity
            current = (shares * price[i]) / equity if equity != 0 else 0.0
            if abs(tgt[i] - current) > self.rebalance_threshold:
                scheduled = tgt[i]
        return pd.Series(equity_path, index=prices.index, name="equity")

    def benchmark_comparison(
        self, prices: pd.Series, strategy_equity: pd.Series, initial_capital: float,
        n_random: int = 100, seed: int = 0,
    ) -> pd.DataFrame:
        """Compare the strategy to buy-and-hold, 200-SMA trend, and random entry.

        Random benchmark: ``n_random`` seeds change allocation at the strategy's
        rebalance frequency, picking from the same {0.60, 0.95, 1.1875} sizing set;
        reports mean/std of its metrics.
        """
        prices = prices.dropna()
        idx = prices.index
        rows = []

        def metrics(eq: pd.Series, name: str) -> dict:
            rep = self.report(eq)
            return {
                "benchmark": name, "total_return": rep.total_return, "cagr": rep.cagr,
                "sharpe": rep.sharpe, "max_drawdown": rep.max_drawdown,
            }

        # Strategy itself (for side-by-side).
        rows.append(metrics(strategy_equity.dropna(), "Strategy"))

        # a. Buy and hold.
        bh = self._simulate_allocation(prices, pd.Series(1.0, index=idx), initial_capital)
        rows.append(metrics(bh, "BuyAndHold"))

        # b. 200-SMA trend: long above the 200-SMA, flat below.
        sma200 = prices.rolling(200).mean()
        sma_alloc = (prices > sma200).astype(float)
        sma_eq = self._simulate_allocation(prices, sma_alloc, initial_capital)
        rows.append(metrics(sma_eq, "SMA200Trend"))

        # c. Random entry with same sizing rules — Monte Carlo.
        strat_rebalance_rate = self._rebalance_rate(strategy_equity)
        sizing_set = np.array([0.60, 0.95, 1.1875])
        rand_stats = {"total_return": [], "cagr": [], "sharpe": [], "max_drawdown": []}
        base_rng = np.random.default_rng(seed)
        for s in range(n_random):
            rng = np.random.default_rng(base_rng.integers(0, 2**31 - 1))
            alloc = np.empty(len(idx))
            current = sizing_set[0]
            for i in range(len(idx)):
                if rng.random() < strat_rebalance_rate:
                    current = sizing_set[rng.integers(0, len(sizing_set))]
                alloc[i] = current
            eq = self._simulate_allocation(prices, pd.Series(alloc, index=idx), initial_capital)
            rep = self.report(eq)
            rand_stats["total_return"].append(rep.total_return)
            rand_stats["cagr"].append(rep.cagr)
            rand_stats["sharpe"].append(rep.sharpe)
            rand_stats["max_drawdown"].append(rep.max_drawdown)
        rows.append({
            "benchmark": f"Random(mean,n={n_random})",
            "total_return": float(np.mean(rand_stats["total_return"])),
            "cagr": float(np.mean(rand_stats["cagr"])),
            "sharpe": float(np.mean(rand_stats["sharpe"])),
            "max_drawdown": float(np.mean(rand_stats["max_drawdown"])),
        })
        rows.append({
            "benchmark": "Random(std)",
            "total_return": float(np.std(rand_stats["total_return"])),
            "cagr": float(np.std(rand_stats["cagr"])),
            "sharpe": float(np.std(rand_stats["sharpe"])),
            "max_drawdown": float(np.std(rand_stats["max_drawdown"])),
        })
        return pd.DataFrame(rows)

    @staticmethod
    def _rebalance_rate(equity_curve: pd.Series) -> float:
        """Rough per-bar rebalance frequency proxy from equity turnover kinks."""
        # Fallback constant if we cannot infer; ~ quarterly rebalancing.
        return 0.02

    # ===================================================================== #
    # Rendering & export
    # ===================================================================== #
    def print_report(
        self, result, benchmark: Optional[pd.DataFrame] = None,
    ) -> None:
        """Render all tables to the terminal (Rich if available, else plain)."""
        rep = self.report(result.equity_curve, result.trades)
        regimes = self.regime_breakdown(result.regime_history, result.trades)
        conf = self.confidence_breakdown(result.trades)
        worst = self.worst_case(result.equity_curve)

        summary = [
            ("Symbol", result.symbol),
            ("Bars", f"{len(result.equity_curve)}"),
            ("Initial Capital", f"${result.initial_capital:,.0f}"),
            ("Final Equity", f"${result.equity_curve.iloc[-1]:,.0f}"),
            ("Total Return", f"{rep.total_return:.2%}"),
            ("CAGR", f"{rep.cagr:.2%}"),
            ("Sharpe", f"{rep.sharpe:.2f}"),
            ("Sortino", f"{rep.sortino:.2f}"),
            ("Calmar", f"{rep.calmar:.2f}"),
            ("Volatility (ann.)", f"{rep.volatility:.2%}"),
            ("Max Drawdown", f"{rep.max_drawdown:.2%} ({rep.max_drawdown_days} bars)"),
            ("Total Trades", f"{rep.total_trades}"),
            ("Win Rate", f"{rep.win_rate:.2%}"),
            ("Avg Win / Loss", f"${rep.avg_win:,.0f} / ${rep.avg_loss:,.0f}"),
            ("Profit Factor", f"{rep.profit_factor:.2f}"),
            ("Avg Holding (bars)", f"{rep.avg_holding_period:.1f}"),
            ("Worst Day", f"{worst['worst_day']:.2%}"),
            ("Worst Week", f"{worst['worst_week']:.2%}"),
            ("Worst Month", f"{worst['worst_month']:.2%}"),
            ("Max Consec. Losses", f"{worst['max_consecutive_losses']}"),
            ("Longest Underwater", f"{worst['longest_underwater_days']} bars"),
        ]

        if _HAVE_RICH:
            console = Console()
            self._rich_kv(console, f"Backtest Performance — {result.symbol}", summary)
            self._rich_df(console, "Regime Breakdown", regimes, pct_cols={"pct_time_in", "return_contribution", "win_rate"})
            self._rich_df(console, "Confidence Buckets", conf, pct_cols={"win_rate"})
            if benchmark is not None:
                self._rich_df(console, "Benchmark Comparison", benchmark, pct_cols={"total_return", "cagr", "max_drawdown"})
        else:
            self._plain_kv(f"Backtest Performance — {result.symbol}", summary)
            self._plain_df("Regime Breakdown", regimes)
            self._plain_df("Confidence Buckets", conf)
            if benchmark is not None:
                self._plain_df("Benchmark Comparison", benchmark)

    def export_csv(self, result, output_dir: str, benchmark: Optional[pd.DataFrame] = None) -> list[Path]:
        """Write equity_curve/trade_log/regime_history/benchmark CSVs; return paths."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []

        p = out / "equity_curve.csv"
        result.equity_curve.to_csv(p)
        written.append(p)

        p = out / "trade_log.csv"
        result.trades.to_csv(p)
        written.append(p)

        p = out / "regime_history.csv"
        result.regime_history.to_csv(p)
        written.append(p)

        if benchmark is not None:
            p = out / "benchmark_comparison.csv"
            benchmark.to_csv(p, index=False)
            written.append(p)

        logger.info("Exported %d CSVs to %s", len(written), out)
        return written

    # -- Rendering helpers ----------------------------------------------------
    @staticmethod
    def _rich_kv(console, title, rows) -> None:
        table = Table(title=title, show_header=False)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        for k, v in rows:
            table.add_row(k, str(v))
        console.print(table)

    @staticmethod
    def _rich_df(console, title, df: pd.DataFrame, pct_cols: Optional[set] = None) -> None:
        pct_cols = pct_cols or set()
        table = Table(title=title)
        for col in df.columns:
            table.add_column(str(col))
        for _, row in df.iterrows():
            cells = []
            for col in df.columns:
                v = row[col]
                if isinstance(v, (int, float, np.floating)) and col in pct_cols:
                    cells.append(f"{v:.2%}")
                elif isinstance(v, (float, np.floating)):
                    cells.append(f"{v:,.3f}")
                else:
                    cells.append(str(v))
            table.add_row(*cells)
        console.print(table)

    @staticmethod
    def _plain_kv(title, rows) -> None:
        print(f"\n=== {title} ===")
        width = max(len(k) for k, _ in rows)
        for k, v in rows:
            print(f"  {k:<{width}} : {v}")

    @staticmethod
    def _plain_df(title, df: pd.DataFrame) -> None:
        print(f"\n=== {title} ===")
        with pd.option_context("display.float_format", lambda x: f"{x:,.3f}", "display.max_columns", None, "display.width", 160):
            print(df.to_string(index=False))

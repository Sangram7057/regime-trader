"""Full walk-forward backtest across tradable symbols, with benchmarks + CSVs.

Pulls real MT5 daily history, runs the Backtester per symbol, prints the full
performance report (metrics, regime breakdown, confidence buckets, benchmarks,
worst-case), and exports CSVs to output/<symbol>/.
"""

import logging
import sys
from pathlib import Path

logging.disable(logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import MetaTrader5 as mt5  # noqa: E402
import pandas as pd  # noqa: E402

import main  # noqa: E402
from backtest.backtester import Backtester  # noqa: E402
from backtest.performance import PerformanceAnalyzer  # noqa: E402

SYMBOLS = ["XAUUSD", "XAGUSD", "US30", "GBPUSD", "EURUSD"]

BT_CFG = {"slippage_pct": 0.0005, "initial_capital": 100000, "train_window": 252,
          "test_window": 126, "step_size": 126, "risk_free_rate": 0.045, "rebalance_threshold": 0.10}
HMM_CFG = {"n_candidates": [3, 4, 5, 6, 7], "n_init": 5, "min_train_bars": 252}
STRAT = {"low_vol_allocation": 0.95, "mid_vol_allocation_trend": 0.95,
         "mid_vol_allocation_no_trend": 0.60, "high_vol_allocation": 0.60,
         "low_vol_leverage": 1.25, "rebalance_threshold": 0.10,
         "uncertainty_size_mult": 0.50, "min_confidence": 0.55}


def hist(sym, n=2200):
    r = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, n)
    if r is None or len(r) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(r)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time").rename(columns={"tick_volume": "volume"})[["open", "high", "low", "close", "volume"]]


def main_run():
    c = main.load_credentials()
    mt5.initialize()
    mt5.login(int(c["username"]), password=c["password"], server=c["server"])
    analyzer = PerformanceAnalyzer(BT_CFG)

    summary = []
    for sym in SYMBOLS:
        df = hist(sym)
        if df.empty or len(df) < 600:
            print(f"\n### {sym}: skipped (no/short history)")
            continue
        print(f"\n{'#' * 70}\n#  {sym}  ({df.index[0].date()} -> {df.index[-1].date()}, {len(df)} bars)\n{'#' * 70}")
        res = Backtester(BT_CFG, HMM_CFG, STRAT).run(df, symbol=sym)
        bench = analyzer.benchmark_comparison(res.prices, res.equity_curve, res.initial_capital, n_random=50)
        analyzer.print_report(res, bench)
        analyzer.export_csv(res, ROOT / "output" / sym, bench)
        rep = analyzer.report(res.equity_curve, res.trades)
        summary.append((sym, rep.total_return, rep.cagr, rep.sharpe, rep.calmar, rep.max_drawdown, rep.win_rate))

    print(f"\n{'=' * 70}\n SUMMARY (all symbols)\n{'=' * 70}")
    print("%-8s %9s %8s %7s %7s %9s %7s" % ("symbol", "totRet", "CAGR", "Sharpe", "Calmar", "maxDD", "win%"))
    for s, tr, cg, sh, ca, dd, wr in summary:
        print("%-8s %8.1f%% %7.1f%% %7.2f %7.2f %8.1f%% %6.0f%%" % (s, tr * 100, cg * 100, sh, ca, dd * 100, wr * 100))
    mt5.shutdown()
    print("\nDONE. CSVs in output/<symbol>/")


if __name__ == "__main__":
    main_run()

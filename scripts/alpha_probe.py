"""Alpha probe: test momentum vs mean-reversion signals with IC + cost-aware backtest.

For each symbol:
  * IC(signal, forward-5d return)  [Spearman]
  * long/short daily-rebalanced backtest with slippage cost -> Sharpe, annual return
  vs buy-and-hold Sharpe.
Plus a cross-sectional momentum portfolio (long top-2 / short bottom-2 by 6m momentum).

Signals:
  MOM126 = 6-month trailing return (time-series momentum)
  MREV20 = -z-score of price vs 20-day mean (fade extensions) — the negative-IC lead
"""

import logging
import sys
from pathlib import Path

logging.disable(logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import MetaTrader5 as mt5  # noqa: E402
import main  # noqa: E402

SYMBOLS = ["XAUUSD", "XAGUSD", "US30", "GBPUSD", "EURUSD"]
COST = 0.0005   # slippage per unit of position turnover
FWD = 5


def hist(sym, n=2200):
    r = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, n)
    if r is None or len(r) == 0:
        return None
    df = pd.DataFrame(r); df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time")["close"].astype(float)


def sharpe(ret):
    ret = ret.dropna()
    return float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() else 0.0


def backtest(signal, r):
    """Daily-rebalanced long/short = sign(signal), lagged 1 day, minus turnover cost."""
    pos = np.sign(signal).shift(1).fillna(0.0)
    turnover = pos.diff().abs().fillna(0.0)
    strat = pos * r - turnover * COST
    return sharpe(strat), float(strat.mean() * 252 * 100)


def run():
    c = main.load_credentials()
    mt5.initialize(); mt5.login(int(c["username"]), password=c["password"], server=c["server"])

    closes, rets = {}, {}
    for s in SYMBOLS:
        cl = hist(s)
        if cl is None or len(cl) < 400:
            continue
        closes[s] = cl
        rets[s] = np.log(cl / cl.shift(1))

    print(f"\nAlpha probe — forward {FWD}d IC + cost-aware L/S backtest (slippage {COST:.2%}/turn)\n" + "=" * 78)
    print("%-8s | %-26s | %-26s | %7s" % ("symbol", "MOMENTUM (126d)", "MEAN-REV (z20 fade)", "B&H Shp"))
    print("%-8s | %8s %7s %7s | %8s %7s %7s | %7s" % ("", "IC", "Sharpe", "ret%", "IC", "Sharpe", "ret%", ""))
    for s in SYMBOLS:
        if s not in closes:
            print("%-8s (no data)" % s); continue
        cl, r = closes[s], rets[s]
        fwd = cl.shift(-FWD) / cl - 1.0
        mom = cl / cl.shift(126) - 1.0
        z20 = (cl - cl.rolling(20).mean()) / cl.rolling(20).std()
        mrev = -z20
        # IC (continuous signal vs forward return)
        d = pd.DataFrame({"mom": mom, "mrev": mrev, "fwd": fwd}).dropna()
        ic_m = spearmanr(d["mom"], d["fwd"]).correlation
        ic_r = spearmanr(d["mrev"], d["fwd"]).correlation
        sm, rm = backtest(mom, r)
        sr, rr = backtest(mrev, r)
        print("%-8s | %+8.3f %7.2f %+6.1f | %+8.3f %7.2f %+6.1f | %7.2f" %
              (s, ic_m, sm, rm, ic_r, sr, rr, sharpe(r)))

    # Cross-sectional momentum portfolio: long top-2 / short bottom-2 by 126d momentum
    syms = list(closes)
    if len(syms) >= 4:
        px = pd.DataFrame(closes).dropna()
        rr = pd.DataFrame({s: rets[s] for s in syms}).reindex(px.index)
        mom = px / px.shift(126) - 1.0
        rank = mom.rank(axis=1)
        n = len(syms)
        w = pd.DataFrame(0.0, index=px.index, columns=syms)
        w[rank >= n - 1] = 1.0       # top 2
        w[rank <= 2] = -1.0          # bottom 2
        w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        port = (w.shift(1) * rr).sum(axis=1)
        cost = (w.diff().abs().sum(axis=1).fillna(0.0)) * COST
        port_net = port - cost
        print("=" * 78)
        print("Cross-sectional momentum (long top-2 / short bottom-2, %d-asset universe): Sharpe=%.2f  ann=%.1f%%"
              % (len(syms), sharpe(port_net), port_net.mean() * 252 * 100))
    print("=" * 78)
    print("Guide: Sharpe > ~0.5 net of costs and IC>0.05 (p-consistent) = worth pursuing.")
    mt5.shutdown()


if __name__ == "__main__":
    run()

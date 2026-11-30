"""Regime predictive-power diagnostic (out-of-sample, no look-ahead).

For each symbol, walk-forward: train HMM on the in-sample window, run the FILTERED
(forward-algorithm) regime over the out-of-sample window, and record for every OOS
bar the regime's volatility rank and return-label rank vs the *forward* 5-day return.

Then measures:
  * IC(vol)  = Spearman( low-vol signal , forward 5d return )   [the strategy's thesis]
  * IC(ret)  = Spearman( return-label rank , forward 5d return ) [does regime return-clustering persist]
  * forward return by vol tier (low/mid/high) with t-stats.

IC ~ 0 => the regimes do NOT predict forward returns (no alpha to build on).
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
from core.hmm_engine import HMMEngine  # noqa: E402
from data.feature_engineering import build_features  # noqa: E402

SYMBOLS = ["XAUUSD", "XAGUSD", "US30", "GBPUSD", "EURUSD"]
HMM_CFG = {"n_candidates": [3, 4, 5], "n_init": 3, "min_train_bars": 252}
TRAIN, TEST, STEP, FWD = 252, 126, 126, 5


def hist(sym, n=2200):
    r = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, n)
    if r is None or len(r) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(r)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time").rename(columns={"tick_volume": "volume"})[["open", "high", "low", "close", "volume"]]


def analyze(sym):
    ohlcv = hist(sym)
    if ohlcv.empty or len(ohlcv) < 700:
        return None
    feats = build_features(ohlcv, dropna=True)
    px = ohlcv.loc[feats.index]
    close = px["close"].to_numpy()
    fwd = np.full(len(close), np.nan)
    fwd[:-FWD] = close[FWD:] / close[:-FWD] - 1.0  # next-5d return
    X = feats.to_numpy(dtype=float)
    n = len(feats)

    vol_pos, ret_pos, fwds = [], [], []
    start = 0
    while start + TRAIN < n:
        is_end = start + TRAIN
        oos_end = min(is_end + TEST, n)
        eng = HMMEngine(HMM_CFG).fit(feats.iloc[start:is_end])
        k = eng.n_regimes
        # rank states by volatility (0=lowest) and by mean return (0=lowest)
        infos = eng.regime_info
        vol_order = sorted(infos, key=lambda s: infos[s].expected_volatility)
        ret_order = sorted(infos, key=lambda s: infos[s].expected_return)
        vrank = {s: i for i, s in enumerate(vol_order)}
        rrank = {s: i for i, s in enumerate(ret_order)}
        states = eng.predict_regime_filtered(X[start:oos_end])  # causal
        for i in range(is_end, oos_end):
            if np.isnan(fwd[i]):
                continue
            st = int(states[i - start])
            vol_pos.append(vrank[st] / max(k - 1, 1))
            ret_pos.append(rrank[st] / max(k - 1, 1))
            fwds.append(fwd[i])
        start += STEP

    vol_pos, ret_pos, fwds = np.array(vol_pos), np.array(ret_pos), np.array(fwds)
    # IC: strategy thesis = LOW vol predicts higher return -> signal = (1 - vol_pos)
    ic_vol, p_vol = spearmanr(1 - vol_pos, fwds)
    ic_ret, p_ret = spearmanr(ret_pos, fwds)

    # forward return by vol tier
    tiers = {}
    for lab, lo, hi in [("low-vol", -0.01, 0.34), ("mid-vol", 0.34, 0.67), ("high-vol", 0.67, 1.01)]:
        m = (vol_pos >= lo) & (vol_pos < hi)
        r = fwds[m]
        if len(r):
            tiers[lab] = (len(r), r.mean() * 100, (r > 0).mean() * 100, r.mean() / (r.std() / np.sqrt(len(r))) if r.std() else 0.0)
    return {"n": len(fwds), "ic_vol": ic_vol, "p_vol": p_vol, "ic_ret": ic_ret, "p_ret": p_ret, "tiers": tiers}


def run():
    c = main.load_credentials()
    mt5.initialize(); mt5.login(int(c["username"]), password=c["password"], server=c["server"])
    print(f"\nRegime predictive power — forward {FWD}-day return, out-of-sample\n" + "=" * 72)
    print("%-8s %6s | %8s %7s | %8s %7s" % ("symbol", "n", "IC(vol)", "p", "IC(ret)", "p"))
    all_ic = []
    for s in SYMBOLS:
        r = analyze(s)
        if r is None:
            print("%-8s   (no data)" % s); continue
        all_ic.append(r["ic_vol"])
        print("%-8s %6d | %+8.3f %7.3f | %+8.3f %7.3f" % (s, r["n"], r["ic_vol"], r["p_vol"], r["ic_ret"], r["p_ret"]))
        for lab, (nn, mean, hit, t) in r["tiers"].items():
            print("           %-9s n=%-5d fwd5=%+6.3f%%  hit=%4.1f%%  t=%+5.2f" % (lab, nn, mean, hit, t))
    print("=" * 72)
    if all_ic:
        print("mean IC(vol) across symbols: %+.3f" % np.mean(all_ic))
    print("\nGuide: |IC|>~0.05 with p<0.05 = weak-but-real signal; IC~0 = noise (no edge).")
    mt5.shutdown()


if __name__ == "__main__":
    run()

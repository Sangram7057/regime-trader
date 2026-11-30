"""Exit-strategy backtest: NO-TP vs FIXED 2:1 vs SCALE-OUT, averaged over HMM seeds.

Discrete trades on the walk-forward HMM regime (long when low/mid vol). Exits:
  NO-TP    : initial -1R stop, or regime turns high-vol.
  FIXED 2:1: -1R stop, or +2R take-profit, or regime.
  SCALE    : at +2R bank HALF (+2R) and move the runner's stop to breakeven, then
             trail the runner with a wide 3xATR stop -> captures 5-10R runners.
Averaged over several HMM random seeds to see past run-to-run instability.
"""

import logging, sys
from pathlib import Path

logging.disable(logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd  # noqa: E402
import MetaTrader5 as mt5  # noqa: E402
import main  # noqa: E402
from core.hmm_engine import HMMEngine  # noqa: E402
from data.feature_engineering import build_features, true_range  # noqa: E402

SYMBOLS = ["XAUUSD", "XAGUSD"]
SEEDS = [1, 2, 3, 4]
BASE_HMM = {"n_candidates": [3, 4], "n_init": 2, "min_train_bars": 252}
TRAIN, TEST, STEP = 252, 126, 126
COST = 0.0005
STOP_ATR_MULT, MIN_STOP, MAX_STOP = 2.0, 0.02, 0.05
TRAIL_ATR = 3.0


def hist(sym, n=2200):
    r = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, n)
    df = pd.DataFrame(r); df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time").rename(columns={"tick_volume": "volume"})[["open", "high", "low", "close", "volume"]]


def regime_timeline(sym, seed):
    ohlcv = hist(sym)
    feats = build_features(ohlcv, dropna=True)
    px = ohlcv.loc[feats.index]
    atr = true_range(px["high"], px["low"], px["close"]).ewm(alpha=1 / 14, adjust=False).mean()
    X = feats.to_numpy(dtype=float)
    n = len(feats); recs = []; start = 0
    cfg = {**BASE_HMM, "random_state": seed}
    while start + TRAIN < n:
        is_end = start + TRAIN; oos_end = min(is_end + TEST, n)
        eng = HMMEngine(cfg).fit(feats.iloc[start:is_end])
        k = eng.n_regimes
        vorder = sorted(eng.regime_info, key=lambda s: eng.regime_info[s].expected_volatility)
        vrank = {s: i / max(k - 1, 1) for i, s in enumerate(vorder)}
        states = eng.predict_regime_filtered(X[start:oos_end])
        for i in range(is_end, oos_end):
            recs.append((px.index[i], px["open"].iloc[i], px["high"].iloc[i], px["low"].iloc[i],
                         px["close"].iloc[i], atr.iloc[i], vrank[int(states[i - start])]))
        start += STEP
    return pd.DataFrame(recs, columns=["date", "open", "high", "low", "close", "atr", "vol_pos"]).set_index("date")


def simulate(df, mode, time_stop=None):
    equity, in_pos = 1.0, False
    entry = risk = peak_price = 0.0; scaled = False; be = False; bars_held = 0
    eq, trades = [], []
    for _, row in df.iterrows():
        h, l, cl, atr, pos = row.high, row.low, row.close, row.atr, row.vol_pos
        if in_pos:
            bars_held += 1
            peak_price = max(peak_price, h)
            ex = None  # full-position exit return
            if mode == "be_fixed":
                cur_stop = entry if be else entry - risk  # breakeven once +1R was reached
                if l <= cur_stop:
                    ex = cur_stop / entry - 1 - COST
                elif h >= entry + 2 * risk:
                    ex = (entry + 2 * risk) / entry - 1 - COST
                elif pos > 0.67:
                    ex = cl / entry - 1 - COST
                if not be and h >= entry + risk:
                    be = True  # arm breakeven for subsequent bars
            elif mode == "scale":
                if not scaled:
                    if l <= entry - risk:
                        ex = (entry - risk) / entry - 1 - COST
                    elif h >= entry + 2 * risk:
                        scaled = True  # bank half; runner trails from next check
                    elif pos > 0.67:
                        ex = cl / entry - 1 - COST
                if scaled and ex is None:
                    rstop = max(entry, peak_price - TRAIL_ATR * atr)
                    if l <= rstop:
                        ex = 0.5 * ((entry + 2 * risk) / entry - 1 - COST) + 0.5 * (rstop / entry - 1 - COST)
                    elif pos > 0.67:
                        ex = 0.5 * ((entry + 2 * risk) / entry - 1 - COST) + 0.5 * (cl / entry - 1 - COST)
            elif mode in ("fixed", "fixed1"):
                R = 1.0 if mode == "fixed1" else 2.0
                if l <= entry - risk:
                    ex = (entry - risk) / entry - 1 - COST
                elif h >= entry + R * risk:
                    ex = (entry + R * risk) / entry - 1 - COST
                elif time_stop and bars_held >= time_stop:
                    ex = cl / entry - 1 - COST  # stalled too long -> book at market
                elif pos > 0.67:
                    ex = cl / entry - 1 - COST
            else:  # none
                if l <= entry - risk:
                    ex = (entry - risk) / entry - 1 - COST
                elif pos > 0.67:
                    ex = cl / entry - 1 - COST
            if ex is not None:
                equity *= (1 + ex); trades.append(ex); in_pos = False; scaled = False; be = False; bars_held = 0
        if not in_pos and pos <= 0.67:
            entry = cl * (1 + COST)
            sd = min(max(STOP_ATR_MULT * atr / cl, MIN_STOP), MAX_STOP)
            risk = entry * sd; peak_price = entry; scaled = False; be = False; bars_held = 0; in_pos = True
        eq.append(equity)
    eqs = pd.Series(eq, index=df.index); rets = eqs.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() else 0.0
    w = [t for t in trades if t > 0]; ls = [t for t in trades if t < 0]
    pf = (sum(w) / abs(sum(ls))) if ls else float("inf")
    dd = float((eqs / eqs.cummax() - 1).min())
    return {"ret": equity - 1, "sharpe": sharpe, "dd": dd, "n": len(trades),
            "wr": (len(w) / len(trades)) if trades else 0.0, "pf": pf}


def run():
    c = main.load_credentials(); mt5.initialize(); mt5.login(int(c["username"]), password=c["password"], server=c["server"])
    # (label, mode, time_stop)
    variants = [("FIXED 2:1", "fixed", None), ("2:1 +TS5", "fixed", 5),
                ("2:1 +TS10", "fixed", 10), ("2:1 +TS15", "fixed", 15)]
    print(f"\nTime-exit backtest averaged over {len(SEEDS)} HMM seeds (walk-forward, 5.7y)\n" + "=" * 74)
    for sym in SYMBOLS:
        acc = {lab: {"ret": [], "sharpe": [], "dd": [], "n": [], "wr": [], "pf": []} for lab, _, _ in variants}
        for seed in SEEDS:
            df = regime_timeline(sym, seed)
            for lab, mode, ts in variants:
                m = simulate(df, mode, time_stop=ts)
                for k in acc[lab]:
                    acc[lab][k].append(m[k])
        print(f"\n{sym}")
        print("  %-11s %14s %11s %8s %7s %6s" % ("variant", "totRet mean±std", "Sharpe", "maxDD", "trades", "PF"))
        for lab, _, _ in variants:
            r = acc[lab]
            print("  %-11s %7.1f%% ± %4.1f%% %8.2f±%.2f %7.1f%% %7.0f %6.2f" % (
                lab, np.mean(r["ret"]) * 100, np.std(r["ret"]) * 100,
                np.mean(r["sharpe"]), np.std(r["sharpe"]), np.mean(r["dd"]) * 100,
                np.mean(r["n"]), np.mean(r["pf"])))
    print("=" * 74)
    mt5.shutdown()


if __name__ == "__main__":
    run()

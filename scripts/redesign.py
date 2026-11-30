"""Redesign test: capture more of metals' uptrend (beta) vs the current selective bot.

Variants (gold+silver book, walk-forward regime, 4 seeds):
  CURRENT   : long only in low/mid vol (<=0.67), 1% risk/trade, 2:1 TP  (what we run)
  LONG-BETA : long unless top-vol crash tier (<=0.85), 2% risk/trade, NO TP (ride trend),
              exit only on stop or crash regime.
  LONG-BETA+: same but invested <=0.90 and 3% risk/trade (more aggressive).
  BUY&HOLD  : hold each symbol the whole period (equal weight) — the beta ceiling.
"""

import logging, sys
from pathlib import Path
from collections import defaultdict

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


def hist(sym, n=2200):
    r = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, n)
    df = pd.DataFrame(r); df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time").rename(columns={"tick_volume": "volume"})[["open", "high", "low", "close", "volume"]]


def regime_timeline(sym, seed):
    ohlcv = hist(sym); feats = build_features(ohlcv, dropna=True); px = ohlcv.loc[feats.index]
    atr = true_range(px["high"], px["low"], px["close"]).ewm(alpha=1 / 14, adjust=False).mean()
    X = feats.to_numpy(dtype=float); n = len(feats); recs = []; start = 0
    cfg = {**BASE_HMM, "random_state": seed}
    while start + TRAIN < n:
        is_end = start + TRAIN; oos_end = min(is_end + TEST, n)
        eng = HMMEngine(cfg).fit(feats.iloc[start:is_end]); k = eng.n_regimes
        vorder = sorted(eng.regime_info, key=lambda s: eng.regime_info[s].expected_volatility)
        vrank = {s: i / max(k - 1, 1) for i, s in enumerate(vorder)}
        states = eng.predict_regime_filtered(X[start:oos_end])
        for i in range(is_end, oos_end):
            recs.append((px.index[i], px["open"].iloc[i], px["high"].iloc[i], px["low"].iloc[i],
                         px["close"].iloc[i], atr.iloc[i], vrank[int(states[i - start])]))
        start += STEP
    return pd.DataFrame(recs, columns=["date", "open", "high", "low", "close", "atr", "vol_pos"]).set_index("date")


def sim(df, invested_thresh, use_tp):
    """-> list of (date, R). Long while vol_pos<=thresh; exit stop / (2:1 TP) / above thresh."""
    in_pos = False; entry = riskp = 0.0; out = []
    for date, row in df.iterrows():
        h, l, cl, atr, pos = row.high, row.low, row.close, row.atr, row.vol_pos
        if in_pos:
            R = None
            if l <= entry - riskp:
                R = -1.0
            elif use_tp and h >= entry + 2 * riskp:
                R = 2.0
            elif pos > invested_thresh:
                R = (cl - entry) / riskp
            if R is not None:
                out.append((date, R - 2 * COST / (riskp / entry))); in_pos = False
        if not in_pos and pos <= invested_thresh:
            entry = cl * (1 + COST)
            sd = min(max(STOP_ATR_MULT * atr / cl, MIN_STOP), MAX_STOP)
            riskp = entry * sd; in_pos = True
    return out


def book(tls, thresh, risk_per_trade, use_tp):
    trades, dates = [], set()
    for s, df in tls.items():
        dates.update(df.index); trades += sim(df, thresh, use_tp)
    idx = sorted(dates); byday = defaultdict(list)
    for d, R in trades:
        byday[d].append(R)
    cur = 1.0; vals = []
    for d in idx:
        for R in byday.get(d, []):
            cur *= (1 + R * risk_per_trade)
        vals.append(cur)
    return metrics(pd.Series(vals, index=idx))


def buyhold(tls):
    # equal-weight hold both symbols, full period
    curves = []
    for s, df in tls.items():
        c = df["close"]; curves.append(c / c.iloc[0])
    port = pd.concat(curves, axis=1).mean(axis=1)
    return metrics(port)


def metrics(eq):
    rets = eq.pct_change().dropna(); yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"cagr": eq.iloc[-1] ** (1 / yrs) - 1,
            "sharpe": float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() else 0.0,
            "dd": float((eq / eq.cummax() - 1).min()), "yrs": yrs}


def run():
    c = main.load_credentials(); mt5.initialize(); mt5.login(int(c["username"]), password=c["password"], server=c["server"])
    tls_by_seed = [{s: regime_timeline(s, seed) for s in SYMBOLS} for seed in SEEDS]
    configs = [
        ("CURRENT (sel, 1%, 2:1TP)", lambda t: book(t, 0.67, 0.01, True)),
        ("LONG-BETA (0.85, 2%, hold)", lambda t: book(t, 0.85, 0.02, False)),
        ("LONG-BETA+ (0.90, 3%, hold)", lambda t: book(t, 0.90, 0.03, False)),
        ("BUY & HOLD (ceiling)", lambda t: buyhold(t)),
    ]
    yrs = None
    print(f"\nRedesign: capture more beta — gold+silver, {len(SEEDS)} seeds\n" + "=" * 68)
    print("  %-28s %11s %8s %9s" % ("config", "CAGR", "Sharpe", "maxDD"))
    for name, fn in configs:
        ms = [fn(t) for t in tls_by_seed]; yrs = ms[0]["yrs"]
        cg = np.mean([m["cagr"] for m in ms]); cs = np.std([m["cagr"] for m in ms])
        sh = np.mean([m["sharpe"] for m in ms]); dd = np.mean([m["dd"] for m in ms])
        print("  %-28s %5.1f%%±%.1f%% %8.2f %8.1f%%   (~$%.0f/yr on $100k)" %
              (name, cg * 100, cs * 100, sh, dd * 100, cg * 100000))
    print("=" * 68)
    mt5.shutdown()


if __name__ == "__main__":
    run()

"""Does adding SHORTS help? A/B the short overlay on the live logic.

Walk-forward HMM regimes (gold+silver, several seeds), fixed 2% stop / 4% TP (2:1),
1% risk/trade (daily_budget 0.02 / 2 symbols), shared-equity portfolio compounding.

Per bar we pick a desired direction from (vol band, trend vs 50EMA); one position is
held per symbol with a 2%/4% bracket, closed/flipped when the desired direction changes.

  LONG-ONLY   : long when vol_pos<=0.67, else flat.               (shorts OFF -> baseline)
  LONG+SHORT  : same, but high-vol (vol_pos>0.67) + downtrend -> SHORT. (what we shipped)
  FULL-MIRROR : long when price>50EMA, short when price<50EMA (all regimes). (pure trend)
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
RISK_PER_TRADE = 0.01
BASE_HMM = {"n_candidates": [3, 4], "n_init": 2, "min_train_bars": 252}
TRAIN, TEST, STEP = 252, 126, 126
COST = 0.0005
STOP, TP = 0.02, 0.04          # fixed 2% stop / 4% target (matches live config)
LONG_THRESH = 0.67             # vol_pos<=this => invested-long band


def hist(sym, n=2200):
    r = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, n)
    df = pd.DataFrame(r); df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.set_index("time").rename(columns={"tick_volume": "volume"})[["open", "high", "low", "close", "volume"]]


def regime_timeline(sym, seed):
    ohlcv = hist(sym); feats = build_features(ohlcv, dropna=True); px = ohlcv.loc[feats.index]
    atr = true_range(px["high"], px["low"], px["close"]).ewm(alpha=1 / 14, adjust=False).mean()
    ema = px["close"].ewm(span=50, adjust=False).mean()
    X = feats.to_numpy(dtype=float); n = len(feats); recs = []; start = 0
    cfg = {**BASE_HMM, "random_state": seed}
    while start + TRAIN < n:
        is_end = start + TRAIN; oos_end = min(is_end + TEST, n)
        eng = HMMEngine(cfg).fit(feats.iloc[start:is_end]); k = eng.n_regimes
        vorder = sorted(eng.regime_info, key=lambda s: eng.regime_info[s].expected_volatility)
        vrank = {s: i / max(k - 1, 1) for i, s in enumerate(vorder)}
        states = eng.predict_regime_filtered(X[start:oos_end])
        for i in range(is_end, oos_end):
            recs.append((px.index[i], px["high"].iloc[i], px["low"].iloc[i], px["close"].iloc[i],
                         atr.iloc[i], vrank[int(states[i - start])], bool(px["close"].iloc[i] > ema.iloc[i])))
        start += STEP
    return pd.DataFrame(recs, columns=["date", "high", "low", "close", "atr", "vol_pos", "up"]).set_index("date")


def desired(vp, up, mode):
    """+1 long, -1 short, 0 flat."""
    if mode == "long_only":
        return 1 if vp <= LONG_THRESH else 0
    if mode == "short_add":
        if vp <= LONG_THRESH:
            return 1
        return -1 if not up else 0          # high-vol downtrend -> short, uptrend -> flat
    # full_mirror: pure trend, long above EMA / short below
    return 1 if up else -1


def sim(df, mode):
    """-> list of (date, R net of cost). One position, 2% stop / 4% TP, flip on dir change."""
    pos = 0; entry = 0.0; out = []
    for date, row in df.iterrows():
        h, l, cl, vp, up = row.high, row.low, row.close, row.vol_pos, row.up
        want = desired(vp, up, mode)
        if pos != 0:
            R = None
            if pos == 1:
                if l <= entry * (1 - STOP): R = -1.0
                elif h >= entry * (1 + TP): R = 2.0
                elif want != 1: R = (cl - entry) / (entry * STOP)
            else:  # short
                if h >= entry * (1 + STOP): R = -1.0
                elif l <= entry * (1 - TP): R = 2.0
                elif want != -1: R = (entry - cl) / (entry * STOP)
            if R is not None:
                out.append((date, R - 2 * COST / STOP)); pos = 0
        if pos == 0 and want != 0:
            entry = cl * (1 + COST * want); pos = want
    return out


def book(tls, mode):
    trades, dates = [], set()
    for _, df in tls.items():
        dates.update(df.index); trades += sim(df, mode)
    byday = defaultdict(list)
    for d, R in trades: byday[d].append(R)
    cur = 1.0; vals = []
    for d in sorted(dates):
        for R in byday.get(d, []): cur *= (1 + R * RISK_PER_TRADE)
        vals.append(cur)
    eq = pd.Series(vals, index=sorted(dates)); rets = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    wins = sum(1 for _, R in trades if R > 0)
    shorts = sum(1 for d, R in [(d, R) for d, R in trades])  # count below via sim reasons omitted
    return {"cagr": eq.iloc[-1] ** (1 / yrs) - 1,
            "sharpe": float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() else 0.0,
            "dd": float((eq / eq.cummax() - 1).min()), "yrs": yrs,
            "ntr": len(trades), "wr": wins / len(trades) if trades else 0.0}


def count_shorts(tls, mode):
    n = 0
    for _, df in tls.items():
        pos = 0; entry = 0.0
        for _, row in df.iterrows():
            want = desired(row.vol_pos, row.up, mode)
            if pos != 0:
                h, l, cl = row.high, row.low, row.close
                done = (pos == 1 and (l <= entry*(1-STOP) or h >= entry*(1+TP) or want != 1)) or \
                       (pos == -1 and (h >= entry*(1+STOP) or l <= entry*(1-TP) or want != -1))
                if done: pos = 0
            if pos == 0 and want != 0:
                entry = row.close * (1 + COST*want); pos = want
                if want == -1: n += 1
    return n


def run():
    c = main.load_credentials(); mt5.initialize(); mt5.login(int(c["username"]), password=c["password"], server=c["server"])
    tls_by_seed = [{s: regime_timeline(s, seed) for s in SYMBOLS} for seed in SEEDS]
    modes = [("LONG-ONLY (shorts off)", "long_only"),
             ("LONG+SHORT (breakdowns)", "short_add"),
             ("FULL-MIRROR (all trends)", "full_mirror")]
    yrs = None
    print(f"\nShort overlay A/B — gold+silver, {len(SEEDS)} seeds, 2%/4% fixed\n" + "=" * 78)
    print("  %-26s %11s %8s %8s %7s %8s" % ("config", "CAGR", "Sharpe", "maxDD", "win%", "#shorts"))
    for name, mode in modes:
        ms = [book(t, mode) for t in tls_by_seed]; yrs = ms[0]["yrs"]
        ns = np.mean([count_shorts(t, mode) for t in tls_by_seed])
        cg = np.mean([m["cagr"] for m in ms]); cs = np.std([m["cagr"] for m in ms])
        sh = np.mean([m["sharpe"] for m in ms]); dd = np.mean([m["dd"] for m in ms])
        wr = np.mean([m["wr"] for m in ms])
        print("  %-26s %5.1f%%±%.1f%% %8.2f %7.1f%% %6.0f%% %8.0f   (~$%.0f/yr)" %
              (name, cg * 100, cs * 100, sh, dd * 100, wr * 100, ns, cg * 100000))
    print("=" * 78)
    print(f"  ({yrs:.1f}y out-of-sample, $100k base. #shorts = avg short trades over run.)")
    mt5.shutdown()


if __name__ == "__main__":
    run()

"""Exact expected return at the LIVE sizing: 2%/day risk (1% per symbol), 2:1 TP.

Simulates gold+silver as one book on shared equity — each trade risks 1% of equity
(daily_risk_budget / 2 symbols), exits at -1R / +2R / regime turn. Reports CAGR,
total return, Sharpe, max-DD averaged over HMM seeds.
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
RISK_PER_TRADE = 0.01            # daily_risk_budget(0.02) / 2 symbols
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
            recs.append((px.index[i], px["high"].iloc[i], px["low"].iloc[i], px["close"].iloc[i], atr.iloc[i], vrank[int(states[i - start])]))
        start += STEP
    return pd.DataFrame(recs, columns=["date", "high", "low", "close", "atr", "vol_pos"]).set_index("date")


def sim_trades(df, max_stop):
    """Fixed 2:1 -> list of (exit_date, R_multiple net of cost, reason)."""
    in_pos = False; entry = riskp = 0.0; out = []
    for date, row in df.iterrows():
        h, l, cl, atr, pos = row.high, row.low, row.close, row.atr, row.vol_pos
        if in_pos:
            R = None; reason = None
            if l <= entry - riskp:
                R, reason = -1.0, "stop"
            elif h >= entry + 2 * riskp:
                R, reason = 2.0, "tp"
            elif pos > 0.67:
                R, reason = (cl - entry) / riskp, "regime"
            if R is not None:
                sd = riskp / entry
                out.append((date, R - 2 * COST / sd, reason))  # cost in R units
                in_pos = False
        if not in_pos and pos <= 0.67:
            entry = cl * (1 + COST)
            sd = min(max(STOP_ATR_MULT * atr / cl, MIN_STOP), max_stop)
            riskp = entry * sd; in_pos = True
    return out


def portfolio(tls, max_stop):
    """tls: dict {symbol: regime-timeline df} (precomputed for this seed)."""
    trades, dates = [], set()
    for s, df in tls.items():
        dates.update(df.index); trades += sim_trades(df, max_stop)
    idx = sorted(dates)
    byday = defaultdict(list)
    for d, R, _ in trades:
        byday[d].append(R)
    cur = 1.0; vals = []
    for d in idx:
        for R in byday.get(d, []):
            cur *= (1 + R * RISK_PER_TRADE)
        vals.append(cur)
    eq = pd.Series(vals, index=idx); rets = eq.pct_change().dropna()
    years = (idx[-1] - idx[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / years) - 1
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() else 0.0
    dd = float((eq / eq.cummax() - 1).min())
    wins = sum(1 for _, R, _ in trades if R > 0)
    return {"cagr": cagr, "sharpe": sharpe, "dd": dd, "years": years,
            "ntr": len(trades), "wr": wins / len(trades) if trades else 0.0, "trades": trades}


def run():
    c = main.load_credentials(); mt5.initialize(); mt5.login(int(c["username"]), password=c["password"], server=c["server"])
    caps = [0.02, 0.025, 0.035, 0.05]  # 2% stop/4% TP  ...  5% stop/10% TP (current)
    tls_by_seed = [{s: regime_timeline(s, seed) for s in SYMBOLS} for seed in SEEDS]
    print(f"\nStop 2%/TP4% vs current — same 1% risk/trade, 2:1 TP, {len(SEEDS)} seeds\n" + "=" * 70)
    print("  %-16s %11s %8s %8s %7s %8s" % ("stop / TP", "CAGR", "Sharpe", "maxDD", "win%", "trades/y"))
    for cap in caps:
        ms = [portfolio(tls, cap) for tls in tls_by_seed]
        yrs = ms[0]["years"]
        cg = np.mean([m["cagr"] for m in ms]); cgs = np.std([m["cagr"] for m in ms])
        sh = np.mean([m["sharpe"] for m in ms]); dd = np.mean([m["dd"] for m in ms])
        wr = np.mean([m["wr"] for m in ms]); tpy = np.mean([m["ntr"] for m in ms]) / yrs
        tag = "  <- YOUR idea" if cap == 0.02 else ("  <- current" if cap == 0.05 else "")
        print("  %-16s %5.1f%%±%.1f%% %8.2f %7.1f%% %6.0f%% %8.0f%s" %
              (f"{cap*100:.1f}% / {cap*200:.0f}%", cg * 100, cgs * 100, sh, dd * 100, wr * 100, tpy, tag))
    print("=" * 70)
    print("  (cash on $100k: CAGR% x 1000 = $/year)")
    mt5.shutdown()


if __name__ == "__main__":
    run()

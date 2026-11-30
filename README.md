# regime-trader

A volatility-regime-based systematic trading system. It uses a Hidden Markov
Model (HMM) to classify the market into volatility regimes, maps each regime to
a target allocation, sizes positions under strict risk governors, and executes
against a MetaQuotes demo/paper account. It ships with a walk-forward
backtester, performance analytics, stress testing, structured logging, a live
terminal dashboard, and email/webhook alerting.

> **Status:** skeleton only. Modules define their public interfaces (class
> stubs, type hints, docstrings); no trading logic is implemented yet.

## Project structure

```
regime-trader/
├─ config/
│  ├─ settings.yaml            # All configuration parameters
│  └─ credentials.yaml.example # Broker/alert credentials template
├─ core/
│  ├─ hmm_engine.py            # HMM regime detection engine
│  ├─ risk_manager.py          # Position sizing, leverage, drawdown limits
│  └─ regime_strategies.py     # Vol-ranked allocation strategies + orchestrator
├─ broker/
│  ├─ metaquotes_client.py     # MetaQuotes demo wrapper
│  ├─ order_executor.py        # Order placement, modification, cancellation
│  └─ position_tracker.py      # Track open positions, P&L
├─ data/
│  ├─ market_data.py           # Real-time and historical data fetching
│  └─ feature_engineering.py   # Technical indicators, feature computation
├─ monitoring/
│  ├─ logger.py                # Structured logging
│  ├─ dashboard.py             # Terminal-based live dashboard
│  └─ alerts.py                # Email/webhook alerts for critical events
├─ backtest/
│  ├─ backtester.py            # Walk-forward allocation backtester
│  ├─ performance.py           # Sharpe, drawdown, regime breakdown, benchmarks
│  └─ stress_test.py           # Crash injection, gap simulation
├─ test/                       # Unit tests (incl. look-ahead-bias checks)
├─ main.py                     # Entry point
├─ requirements.txt
└─ .env.example
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Configuration

1. Copy the environment template and fill in your MetaQuotes demo credentials:

   ```bash
   cp .env.example .env
   ```

   ```
   METAQUOTES_USERNAME=your_username
   METAQUOTES_PASSWORD=your_password
   METAQUOTES_PAPER=true
   ```

2. (Optional) Copy the credentials template for SMTP/webhook alerts:

   ```bash
   cp config/credentials.yaml.example config/credentials.yaml
   ```

3. Tune parameters in [`config/settings.yaml`](config/settings.yaml). Sections:
   `broker`, `hmm`, `strategy`, `risk`, `backtest`, `monitoring`.

> `.env` and `config/credentials.yaml` are gitignored — never commit secrets.

## Usage

```bash
# Live / paper trading loop (places risk-checked orders on the demo account)
python main.py

# Full pipeline with NO orders (features -> HMM -> strategy -> risk, logged only)
python main.py --dry-run

# Train (or retrain) the HMM model(s) and exit
python main.py --train-only --symbols XAUUSD

# Walk-forward backtest (real MT5 history when connected, else CSV/synthetic)
python main.py --backtest --symbols XAUUSD --start 2019-01-01 --end 2024-12-31

# Backtest + benchmark comparison and/or stress tests
python main.py --backtest --compare
python main.py --backtest --stress-test
```

Models are cached under `models/` and auto-retrained when missing or older than
7 days. On `SIGINT`/`SIGTERM` the loop saves `state_snapshot.json` and exits
**without** closing positions (their stops stay in place).

## Monitoring & dashboards

The running loop writes structured JSON logs to `logs/` (`main.log`, `trades.log`,
`alerts.log`, `regime.log`; rotating 10 MB × 30) and a live `dashboard_state.json`
snapshot each refresh. Two dashboards read that snapshot:

```bash
# Terminal (rich) — live, color-coded, refreshes every 5s (Ctrl+C to exit)
python main.py --dashboard

# Web (Streamlit) — browser UI, auto-refreshing
streamlit run monitoring/streamlit_app.py
```

Alerts (regime change, circuit breaker, large P&L, feed/API loss, retrain,
flicker) go to the console and `alerts.log`, plus email/webhook when configured
under `credentials["alerts"]` — rate-limited to one per event type per 15 minutes.

## Testing

```bash
pytest
```

## Configuration reference

| Section      | Purpose                                                            |
|--------------|-------------------------------------------------------------------|
| `broker`     | Paper-trading flag, symbol universe, timeframe                    |
| `hmm`        | Candidate states, restarts, covariance, stability/flicker filters |
| `strategy`   | Per-regime allocations, leverage, rebalance & uncertainty sizing  |
| `risk`       | Per-trade risk, exposure/leverage caps, drawdown governors        |
| `backtest`   | Slippage, capital, walk-forward windows, risk-free rate           |
| `monitoring` | Dashboard refresh cadence, alert rate limiting                    |

## Disclaimer

This software is for research and educational purposes. Trading involves
substantial risk of loss. Run against a demo/paper account (`paper_trading:
true`) until thoroughly validated.
```

# =============================================================================
# regime-trader auto-start launcher
# Starts MT5 + Docker Desktop, waits for MT5, then launches (detached, hidden):
#   - live_monitor (Prometheus exporter :9108)
#   - Streamlit dashboard (:8502)
#   - the trading bot (main.py)
#   - Grafana + Prometheus containers (docker compose)
# Each service is only started if it is not already running (idempotent), so this
# is safe to run at logon AND on demand.
# =============================================================================
$ErrorActionPreference = 'SilentlyContinue'
$root = 'D:\Gold Trading Bot MT5\regime-trader'
$logs = Join-Path $root 'logs\autostart'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
Set-Location $root

function Log($m) { "$(Get-Date -Format o)  $m" | Out-File -Append -Encoding utf8 (Join-Path $logs 'launcher.log') }
Log "launcher start"

# 1. Docker Desktop
if (-not (Get-Process 'Docker Desktop' -ErrorAction SilentlyContinue)) {
    Start-Process 'C:\Program Files\Docker\Docker\Docker Desktop.exe'; Log 'started Docker Desktop'
}
# 2. MetaTrader 5 terminal
if (-not (Get-Process terminal64 -ErrorAction SilentlyContinue)) {
    Start-Process 'C:\Program Files\MetaTrader 5\terminal64.exe'; Log 'started MT5'
}
# 3. Wait for MT5 to be ready
python "$root\scripts\wait_mt5.py" 2>&1 | Out-File -Append -Encoding utf8 (Join-Path $logs 'launcher.log')

# 4. Helper: start a detached, hidden python service if its health URL is down
function Start-IfDown($url, $argList, $name) {
    try { Invoke-WebRequest -Uri $url -TimeoutSec 2 -UseBasicParsing | Out-Null; Log "$name already up"; return } catch {}
    Start-Process -WindowStyle Hidden -FilePath 'python' -ArgumentList $argList -WorkingDirectory $root `
        -RedirectStandardOutput "$logs\$name.out.log" -RedirectStandardError "$logs\$name.err.log"
    Log "started $name"
}
Start-IfDown 'http://localhost:9108/metrics' @('-m','monitoring.live_monitor','--interval','10','--metrics-port','9108') 'monitor'
Start-IfDown 'http://localhost:8502/_stcore/health' @('-m','streamlit','run','monitoring/streamlit_app.py','--server.headless','true','--server.port','8502','--browser.gatherUsageStats','false') 'streamlit'

# 5. Trading bot — only if not already running (avoid duplicate order-placing bots)
$bot = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*main.py*' }
if (-not $bot) {
    Start-Process -WindowStyle Hidden -FilePath 'python' -ArgumentList @('main.py') -WorkingDirectory $root `
        -RedirectStandardOutput "$logs\bot.out.log" -RedirectStandardError "$logs\bot.err.log"
    Log 'started bot'
} else { Log 'bot already running' }

# 6. Grafana + Prometheus (wait for the Docker engine, then compose up)
$deadline = (Get-Date).AddSeconds(150)
while ((Get-Date) -lt $deadline) { docker info *> $null; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 5 }
docker compose -f "$root\monitoring\grafana\docker-compose.yml" up -d 2>&1 | Out-File -Append -Encoding utf8 (Join-Path $logs 'launcher.log')
Log 'launcher done'

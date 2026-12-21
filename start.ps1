param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$gateway = Join-Path (Split-Path -Parent $root) 'llm-inference-gateway'
$venv = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'artifacts'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
function Test-Health([string]$Url) {
    try { return (Invoke-RestMethod -Uri $Url -TimeoutSec 3).status -eq 'ok' } catch { return $false }
}
function Wait-Health([string]$Url, [int]$Seconds) {
    for ($i = 0; $i -lt $Seconds; $i++) { if (Test-Health $Url) { return $true }; Start-Sleep -Seconds 1 }
    return $false
}
if (-not (Test-Path $venv)) { throw "AskData venv not found at $venv. Run: python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e '.[dev,rag]'" }
if (-not (Test-Health 'http://127.0.0.1:8000/health')) {
    $gatewayStarter = Join-Path $gateway 'scripts\start_strong_only_product.ps1'
    if (-not (Test-Path $gatewayStarter)) { throw "Gateway starter not found at $gatewayStarter" }
    Write-Host 'Starting LLM Inference Gateway (Qwen2.5-14B)...'
    Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $gatewayStarter) -WindowStyle Hidden
    if (-not (Wait-Health 'http://127.0.0.1:8000/health' 90)) { throw 'Gateway did not become healthy within 90 seconds.' }
}
if (-not (Test-Health 'http://127.0.0.1:8010/health')) {
    Write-Host 'Starting AskData Local...'
    $proc = Start-Process -FilePath $venv -ArgumentList @('-m', 'uvicorn', 'askdata.main:app', '--host', '127.0.0.1', '--port', '8010', '--log-level', 'info') -WorkingDirectory $root -RedirectStandardOutput (Join-Path $logDir 'server.out.log') -RedirectStandardError (Join-Path $logDir 'server.err.log') -WindowStyle Hidden -PassThru
    $proc.Id | Set-Content (Join-Path $logDir 'server.pid')
    if (-not (Wait-Health 'http://127.0.0.1:8010/health' 30)) { throw 'AskData Local did not become healthy within 30 seconds.' }
}
$docker = Get-Command docker -ErrorAction SilentlyContinue
if ($docker) {
    & docker image inspect askdata-sandbox:py312 *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Building optional Docker sandbox image...'
        & docker build -t askdata-sandbox:py312 (Join-Path $root 'docker\sandbox')
    }
} else { Write-Warning 'Docker not found: code-analysis route will honestly report unavailable; SQL and docs still work.' }
$sandbox = try { (Invoke-RestMethod 'http://127.0.0.1:8010/api/sandbox/health' -TimeoutSec 3).available } catch { $false }
Write-Host ''
Write-Host 'AskData Local : http://127.0.0.1:8010' -ForegroundColor Cyan
Write-Host 'Gateway demo  : http://127.0.0.1:8000/demo'
Write-Host ('Docker sandbox: ' + $(if ($sandbox) { 'available' } else { 'not available from this shell (SQL/docs still work)' }))
if (-not $NoBrowser) { Start-Process 'http://127.0.0.1:8010' }

# BridgeCall on this PC, published with a free Cloudflare quick tunnel (no account, no card).
#   powershell -ExecutionPolicy Bypass -File .\run_local.ps1
# First run installs Python packages and downloads the models (~1.5 GB) into ~\.bridgecall.
# The public https link is printed by cloudflared ("https://<random>.trycloudflare.com");
# it changes every time this script starts. Stop everything with Ctrl+C.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Home_ = Join-Path $HOME '.bridgecall'           # short path: avoids Windows' 260-char limit in pip installs
$Venv = Join-Path $Home_ 'venv'
$Py = Join-Path $Venv 'Scripts\python.exe'
New-Item -ItemType Directory -Force $Home_ | Out-Null

$env:MODEL_CACHE = Join-Path $Home_ 'models'
$env:KEYS_DB = Join-Path $Home_ 'keys.db'
$env:INFER_DEVICE = 'cpu'
$env:ENABLE_INFERENCE = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:PYTHONIOENCODING = 'utf-8'
$Port = 8000

if (-not (Test-Path $Py)) {
    Write-Host '== Creating Python environment (one time) ==' -ForegroundColor Cyan
    py -3.12 -m venv $Venv 2>$null; if (-not (Test-Path $Py)) { python -m venv $Venv }
    & $Py -m pip install --upgrade pip --quiet
}
Write-Host '== Installing / checking packages ==' -ForegroundColor Cyan
& $Py -m pip install --quiet -r (Join-Path $Root 'requirements-inference.txt')

if (-not (Get-Command cloudflared -ErrorAction SilentlyContinue)) {
    Write-Host '== Installing cloudflared (Cloudflare tunnel client) ==' -ForegroundColor Cyan
    winget install --id Cloudflare.cloudflared -e --accept-source-agreements --accept-package-agreements
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}

Push-Location $Root
try {
    $hasKey = & $Py -c "from server.auth import KeyStore; print(KeyStore().has_keys())"
    if ($hasKey -ne 'True') {
        Write-Host "`n== Your first API key (save it now; it is not shown again) ==" -ForegroundColor Yellow
        & $Py -m server.keys create owner
        Write-Host 'Make more keys later with:  ~\.bridgecall\venv\Scripts\python -m server.keys create NAME' -ForegroundColor DarkGray
    }

    Write-Host "`n== Starting the model server on http://localhost:$Port (loading models ~1 min) ==" -ForegroundColor Cyan
    $server = Start-Process -FilePath $Py -ArgumentList '-m', 'uvicorn', 'server.app:app', '--host', '127.0.0.1', '--port', "$Port", '--ws-max-size', '2097152' -WorkingDirectory $Root -NoNewWindow -PassThru
    do { Start-Sleep 3; try { $ok = (Invoke-RestMethod "http://127.0.0.1:$Port/healthz" -TimeoutSec 2).ok } catch { $ok = $false } } until ($ok -or $server.HasExited)
    if ($server.HasExited) { throw 'The server stopped while starting; see the messages above.' }

    Write-Host "`n== Public link: look for https://....trycloudflare.com below ==" -ForegroundColor Green
    Write-Host '   Open it on both devices. API docs: <that link>/docs' -ForegroundColor Green
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$Port"
}
finally {
    if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force }
    Pop-Location
}

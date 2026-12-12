<#
.SYNOPSIS
    Launches the NEPSE Quantitative Analytics Platform (FastAPI + Next.js Terminal).
.DESCRIPTION
    Starts the FastAPI quantitative backend on http://localhost:8000 and the
    dark-mode Next.js terminal on http://localhost:3000 in separate windows.
.EXAMPLE
    .\run_platform.ps1
    .\run_platform.ps1 -RebuildData
#>
param(
    [switch]$RebuildData
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $RootDir "frontend"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Create it with: py -3.12 -m venv .venv && .venv\Scripts\python.exe -m pip install -r requirements.txt"
}

if ($RebuildData) {
    Write-Host "[1/4] Generating synthetic NEPSE dataset & running Phase 1..." -ForegroundColor Cyan
    & $VenvPython -c "from data_pipeline.mock_generator import NepseSyntheticDataGenerator; from data_pipeline.pipeline import run_phase1; NepseSyntheticDataGenerator().generate_all(); run_phase1()"
    Write-Host "[2/4] Running Phase 2 feature engineering..." -ForegroundColor Cyan
    & $VenvPython -c "from features.pipeline import run_phase2; run_phase2()"
    Write-Host "[3/4] Running Phase 3 walk-forward ensemble training..." -ForegroundColor Cyan
    & $VenvPython -m models.train_pipeline
    Write-Host "[4/4] Running Phase 4 NEPSE T+2 backtest & per-stock optimizer..." -ForegroundColor Cyan
    & $VenvPython -m backtest.run_backtest
    & $VenvPython -m backtest.stock_optimizer
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Installing Next.js frontend dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm install
    Pop-Location
}

Write-Host "Starting NEPSE Quant FastAPI Backend on http://localhost:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$RootDir'; & '$VenvPython' -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload"

Write-Host "Starting NEPSE Quant Next.js Terminal on http://localhost:3000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$FrontendDir'; npm run dev"

Write-Host ""
Write-Host "Platform launching:" -ForegroundColor Cyan
Write-Host "  Backend API Docs : http://localhost:8000/docs"
Write-Host "  Quant Terminal   : http://localhost:3000"

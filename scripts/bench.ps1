# bench.ps1 — 跑分阶段计时（需要独占 GPU；先停掉产线）
param([int]$Pages = 12, [int]$Books = 2)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$py = if ($env:KB_PY) { $env:KB_PY } else { Join-Path $Root '.venv\Scripts\python.exe' }

$busy = & nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>$null
if ($busy) {
    Write-Host "WARN: GPU 上还有进程在跑（$busy），测出来的数会偏高。" -ForegroundColor Yellow
    Write-Host "      生产环境请先 stop-all，再测。" -ForegroundColor Yellow
}

& $py (Join-Path $Root 'benchmarks\stage_profile.py') $Pages $Books

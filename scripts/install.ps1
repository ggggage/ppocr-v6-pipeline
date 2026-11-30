# install.ps1 — 生成目录骨架并自检依赖/模型（不改任何系统设置）
$ErrorActionPreference = 'Continue'
$Root = Split-Path $PSScriptRoot -Parent
Write-Host "package root: $Root"

# 1) 目录
foreach ($d in @('inbox', 'data', 'data\_work', 'data\_work\logs', 'models')) {
    $p = Join-Path $Root $d
    if (-not (Test-Path $p)) { New-Item -ItemType Directory -Path $p -Force | Out-Null; Write-Host "  created $d" }
}

# 2) 解释器
$py = if ($env:KB_PY) { $env:KB_PY } else { Join-Path $Root '.venv\Scripts\python.exe' }
if (Test-Path $py) {
    Write-Host "python: $py"
    & $py -c "import sys,onnxruntime as o;print('  python',sys.version.split()[0]);print('  ort',o.__version__,[p for p in o.get_available_providers() if 'CUDA' in p] or 'NO CUDA')"
} else {
    Write-Host "python: NOT FOUND ($py)" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv; .\.venv\Scripts\pip install -r src\requirements.txt"
}

# 3) 模型
$models = if ($env:KB_MODELS) { $env:KB_MODELS } else { Join-Path $Root 'models' }
$need = @(
    'PP-OCRv6_medium_det_onnx\inference.onnx',
    'PP-OCRv6_medium_rec_onnx\inference.onnx',
    'PP-OCRv6_medium_rec_onnx\inference.yml'
)
$miss = 0
foreach ($m in $need) {
    $p = Join-Path $models $m
    if (Test-Path $p) { Write-Host "  ok   $m" } else { Write-Host "  MISS $m" -ForegroundColor Yellow; $miss++ }
}
$a = Join-Path $models 'rec_fp16_argmax_v2.onnx'
if (Test-Path $a) { Write-Host '  ok   rec_fp16_argmax_v2.onnx (rec 约 2x)' }
else { Write-Host '  opt  rec_fp16_argmax_v2.onnx 不存在 → rec 走原模型，慢约 2 倍' -ForegroundColor Yellow }

Write-Host ''
if ($miss -eq 0) {
    Write-Host 'next:'
    Write-Host "  $py src\stage0_scan.py"
    Write-Host "  $py src\stage1_text.py"
    Write-Host "  $py src\stage2_pipe1.py            # 或交给 runtime\ocr_supervisor.ps1"
} else {
    Write-Host '先按 ATTRIBUTION.md 放好模型再继续。' -ForegroundColor Yellow
}

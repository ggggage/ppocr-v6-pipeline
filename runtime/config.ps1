# config.ps1 — 运行期路径（全部可由环境变量覆盖，默认相对包根）
$ErrorActionPreference = 'Continue'
$Root        = Split-Path $PSScriptRoot -Parent

$OCR_WS      = $Root
$OCR_KB      = Join-Path $Root 'src'
$OCR_TOOLS   = Join-Path $Root 'tools'
$OCR_RUNTIME = $PSScriptRoot
$OCR_MODELS  = if ($env:KB_MODELS) { $env:KB_MODELS } else { Join-Path $Root 'models' }

$OCR_VENV    = if ($env:KB_VENV) { $env:KB_VENV } else { Join-Path $Root '.venv' }
$OCR_PY      = if ($env:KB_PY) { $env:KB_PY } else { Join-Path $OCR_VENV 'Scripts\python.exe' }
$OCR_CAPI    = if ($env:ORT_CAPI) { $env:ORT_CAPI } else { '' }

$KB_DATA     = if ($env:KB_DST) { $env:KB_DST } else { Join-Path $Root 'data' }
$KB_LOGS     = Join-Path $KB_DATA '_work\logs'
$KB_DB       = Join-Path $KB_DATA 'kb.db'
$KB_CKPT     = Join-Path $KB_DATA '_work\ckpt'

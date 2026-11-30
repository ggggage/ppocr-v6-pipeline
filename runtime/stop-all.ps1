# stop-all.ps1 — 停止本包启动的全部常驻进程（必须 /T 杀进程树）
# 顺序很重要：先杀监督器，否则它 30 秒内会把流水线拉回来。
param([switch]$PurgeCkpt)
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
. (Join-Path $PSScriptRoot 'config.ps1')

function KillMatching($pattern, $name, $requireTree = $true) {
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match $pattern }
    if (-not $procs) { Write-Output ("  (none) " + $name); return 0 }
    $n = 0
    foreach ($p in $procs) {
        $killArgs = if ($requireTree) { "/PID $($p.ProcessId) /T /F" } else { "/PID $($p.ProcessId) /F" }
        cmd /c "taskkill $killArgs >nul 2>&1"
        if ($LASTEXITCODE -eq 0) { $n++ }
    }
    Write-Output ("  killed {0}  {1}" -f $n, $name)
    return $n
}

Write-Output '[1/3] 监督器（必须先杀，否则会重启流水线）'
KillMatching 'ocr_supervisor\.ps1' 'ocr_supervisor.ps1' | Out-Null
Start-Sleep -Seconds 2

Write-Output '[2/3] 主流水线进程树'
KillMatching 'stage2_pipe1' 'stage2_pipe1.py (/T)' | Out-Null
Start-Sleep -Seconds 2

Write-Output '[3/3] 遗留 spawn 孤儿（父进程已死、占用显存）'
$all = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
$live = @($all.ProcessId)
$k = 0
foreach ($x in $all) {
    if ($x.CommandLine -like '*multiprocessing.spawn*') {
        $m = [regex]::Match($x.CommandLine, 'parent_pid=(\d+)')
        if ($m.Success -and ($live -notcontains [int]$m.Groups[1].Value)) {
            cmd /c "taskkill /PID $($x.ProcessId) /T /F >nul 2>&1" | Out-Null
            $k++
        }
    }
}
Write-Output ("  cleaned {0} orphan spawn processes" -f $k)

# 页级断点：停机后未完成书的台账即残留。不指定 -PurgeCkpt 也安全：
# 下次启动时 recover_stale() 会自己清理一遍。
if ($PurgeCkpt) {
    Write-Output '[+] 页级断点清理（丢弃未完成页）'
    if (Test-Path $KB_CKPT) {
        $n = @(Get-ChildItem $KB_CKPT -Filter *.jsonl -ErrorAction SilentlyContinue).Count
        Remove-Item (Join-Path $KB_CKPT '*.jsonl') -Force -ErrorAction SilentlyContinue
        Write-Output ("  discarded {0} checkpoint files" -f $n)
    } else {
        Write-Output '  (no ckpt dir)'
    }
} else {
    Write-Output '[i] 未指定 -PurgeCkpt；未完成页残留将在下次启动时自动丢弃'
}
Write-Output '--- stop-all done ---'

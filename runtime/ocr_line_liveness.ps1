# ocr_line_liveness.ps1 —— 产线判活与启动闸门的判定函数（便于单测）
#
# 背景（历史事故 / 历史事故）:
#   监督器原来只按"日志 60s 内是否被写过"决定要不要拉起新 run；pipe1 正常跑完一批后
#   日志停在收尾行，60s 内仍"新鲜" ⇒ 误判还在跑 ⇒ 空转 108s（中位，215 次统计）。
#   v2 试过"日志结尾是收尾行就 bypass"，实测不够：正常结束时最后一行常是
#   `[assets] ... 归档落盘`，而且被杀掉的 run 根本没有收尾行 ⇒ 仍要等 100s 左右。
#   v3: **没有 pipe1 进程 + 有 pending + 日志已 20s 未变** ⇒ 立即拉起。
#
# 安全边界:
#   * 还有任何 pipe1 进程（Pipe1Count>0）→ 绝不 bypass
#   * 我们那个 pid 还活着（PrevAlive）→ 绝不 bypass
#   * 没有 pending 作业 → 不拉起
#   * 日志 20s 内刚被写过 → 仍走老闸门（防止和"正在启动/正在退出"的进程抢跑）

function LogEndsCleanly {
    param([string]$Path)
    if (-not $Path -or -not (Test-Path $Path)) { return $false }
    try {
        $fs = [System.IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
        try {
            $len = $fs.Length
            $take = [Math]::Min(4096, $len)
            $fs.Seek($len - $take, 'Begin') | Out-Null
            $buf = New-Object byte[] $take
            $fs.Read($buf, 0, $take) | Out-Null
            $txt = [System.Text.Encoding]::UTF8.GetString($buf)
        } finally { $fs.Close() }
    } catch { return $false }
    if ($txt -match '总耗时:') { return $true }
    if ($txt -match '队列为空') { return $true }
    return $false
}

function ShouldBypassStartGate {
    param(
        [int]$PrevPid,        # 本监督器上一轮启动的 pipe1（可能为 0）
        [bool]$PrevAlive,     # 那个 pid 现在是否还活着
        [int]$Pipe1Count,     # 当前系统里 pipe1 进程数（应为 0）
        [string]$LogPath,     # 最新的 pipe1-prod 日志
        [int]$Pending,        # 队列里 pending 的 ocr 作业数
        [int]$LogAgeSec = 9999,   # 最新日志距今多少秒没写过
        [int]$MinQuietSec = 20    # 判定"没人写了"的静默阈值
    )
    if ($PrevAlive) { return $false }
    if ($Pipe1Count -gt 0) { return $false }
    if ($Pending -le 0) { return $false }
    if ($LogAgeSec -lt $MinQuietSec) { return $false }
    # 到这里说明：没有 pipe1、有活、日志已静默 ≥20s ⇒ 上一轮一定结束了
    return $true
}

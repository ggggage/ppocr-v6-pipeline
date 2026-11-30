# OCR 生产监督器 v3 (2026-09-29) —— 最小实现 + 预防措施
#   v2 修复: 命名互斥体单实例 / 记住自己启动的 pid / 启动后 45s 复查
#   v3 预防(针对 09-29 停摆事故):
#     ① 启动闸门: 连续两次扫描为空(间隔≥25s) 且 最新日志 >120s 未更新, 才允许启动
#        —— 防 CIM 瞬时读不到 CommandLine 时重复拉起第二份 pipe1(两引擎同抢 8GB 显存)
#     ② 熔断隔离: 同一本书 60 分钟内被杀 ≥3 次 → 自动隔离(priority=-5000)并继续下一本
#        —— 该书跑不完就不该无限重试(管线无断点续跑)
#     ③ 抖动告警: 30 分钟内回收 ≥6 次 → 写 NEEDS-ATTENTION.txt
#     ④ 健康快照: 每轮写 <data>\_work\logs\pipeline-health.txt(一条命令即可出报告)
# 自执行常驻, 非 cron。日志: <data>\_work\logs\pipe1-prod-*.log/.err
$ErrorActionPreference = "Continue"
# ---- 路径（全部来自包内布局；可用环境变量覆盖）----
$Root     = Split-Path $PSScriptRoot -Parent
$py       = if ($env:KB_PY) { $env:KB_PY } else { Join-Path $Root '.venv\Scripts\python.exe' }
$toolPy   = $py
$cwd      = if ($env:KB_SRC_DIR) { $env:KB_SRC_DIR } else { Join-Path $Root 'src' }
$KB_DATA  = if ($env:KB_DST) { $env:KB_DST } else { Join-Path $Root 'data' }
$logDir   = Join-Path $KB_DATA '_work\logs'
$capi     = if ($env:ORT_CAPI) { $env:ORT_CAPI } else { '' }
$hist     = Join-Path $logDir "pipe1-prod-history.log"
$health   = Join-Path $logDir "pipeline-health.txt"
$attn     = Join-Path $logDir "NEEDS-ATTENTION.txt"
$stateF   = Join-Path $Root 'runtime\ocr_supervisor_state.json'
$qscript  = Join-Path $Root 'tools\quarantine_book.py'
$demote   = Join-Path $Root 'tools\demote_book.py'
$memLimitMB = 24576    # 2026-09-29 当时确定: 20.5GB → 24GB(超大页扫描件 675MB/页 时单进程 RSS 会到 17-18GB)
if ($env:OCR_MEM_LIMIT_MB) { $memLimitMB = [int]$env:OCR_MEM_LIMIT_MB }

# 2026-11-14 历史事故: 判活/启动闸门的判定函数抽到独立文件（便于单测，见 runtime\ocr_line_liveness.ps1
try { . (Join-Path $PSScriptRoot 'ocr_line_liveness.ps1') }
catch { Write-Host ("WARN: 无法加载 ocr_line_liveness.ps1: {0}" -f $_.Exception.Message) }
if (-not (Get-Command ShouldBypassStartGate -ErrorAction SilentlyContinue)) {
    # 兜底：模块缺失时退化为"永不 bypass"（保持旧行为，不影响生产）
    function ShouldBypassStartGate { param($PrevPid, $PrevAlive, $LogPath, $Pending) return $false }
    function LogEndsCleanly { param($Path) return $false }
}

$mtx = New-Object System.Threading.Mutex($false, "Global\OCRPipe1Supervisor3")
if (-not $mtx.WaitOne(0)) { exit 0 }

function Hist($m) {
    $line = "{0} | {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    try { Add-Content -Path $hist -Value $line -Encoding UTF8 } catch { }
}
function Attn($m) {
    $line = "{0} | {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    try { Add-Content -Path $attn -Value $line -Encoding UTF8 } catch { }
    Hist ("NEEDS-ATTENTION: " + $m)
}
function Pipe1Procs {
    # 2026-09-29: 主通道改成「history 最后一条 start 行 + Get-Process 验证」——
    #   实测监督器进程里 Get-CimInstance 不可用(而 Get-Process/Select-String 正常),
    #   导致它看不到已在跑的 pipe1(老监督器能看见只因为它自己记着 pid)。
    $out = @()
    if (Test-Path $hist) {
        $m = Select-String -Path $hist -Pattern '^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| start pipe1 pid=(\d+)' -ErrorAction SilentlyContinue | Select-Object -Last 1
        if ($m) {
            $hp = [int]$m.Matches[0].Groups[2].Value
            $p = Get-Process -Id $hp -ErrorAction SilentlyContinue
            if ($p -and $p.ProcessName -like 'python*') {
                $ok = $true
                try {
                    $ht = [datetime]::ParseExact($m.Matches[0].Groups[1].Value, 'yyyy-MM-dd HH:mm:ss', $null)
                    if ([math]::Abs(((New-TimeSpan -Start $ht -End $p.StartTime).TotalSeconds)) -gt 300) { $ok = $false }
                } catch { }
                if ($ok) { $out += [pscustomobject]@{ ProcessId = $p.Id } }
            }
        }
    }
    if ($out.Count -eq 0) {
        # 兜底: CIM 扫描(该上下文里 CIM 可用时)
        $out = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match 'stage2_pipe1' })
    }
    return $out
}
function NewestLog {
    Get-ChildItem (Join-Path $logDir "pipe1-prod-*.log") -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "*history*" } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
}
function LogAgeSec {
    $lg = NewestLog
    if (-not $lg) { return 99999 }
    return [int]((New-TimeSpan -Start $lg.LastWriteTime -End (Get-Date)).TotalSeconds)
}
function PagesStall {
    # 2026-10-30 历史事故: "日志在刷新但页面不再产出"的僵死检测。
    #   背景: book 87191 13:09:25 起页数冻结, 但 pipe1 每 20s 仍打印"进度:"行,
    #   LogAgeSec 一直是 ~7s → 只看日志年龄的 reaper 永远不触发, GPU 空转 7 分钟。
    #   2026-10-30 20:05 首版上线后误杀 book 66584: 当时"上一本归档超时 180s + 987 页预渲染 3.7 分钟"
    #   期间页数同样不涨, 但流水线活着。故加两条:
    #     ①活动信号: 最后一条进度行之后若出现 [prerender]/[assets]/[finalize]/[ckpt]/warmup 行 → 视为存活, 续期
    #        (刻意不含 [stall-break]: 那是报警行, 会每 90s 重复, 不能当成活着)
    #     ②硬上限: 无论有无活动信号, 页数 1800s 不涨一律判定僵死
    #   另把当前书页数 $script:pgNpages 暴露给调用方, 用于按书大小放宽阈值(大书预渲染本来就慢)。
    #   返回 -1 表示无从判断(无日志/无进度行); 返回 0 表示刚刚有进展或刚重置基线。
    $lg = NewestLog
    if (-not $lg) { return -1 }
    try {
        $tail = Get-Content -LiteralPath $lg.FullName -Tail 250 -Encoding UTF8 -ErrorAction Stop
    } catch { return -1 }
    $progIdx = -1; $actIdx = -1; $pages = -1
    for ($i = 0; $i -lt $tail.Count; $i++) {
        $L = $tail[$i]
        if ($L -match '进度: 已处理 (\d+), 完成 (\d+), 失败 (\d+), 页数 (\d+),') {
            $progIdx = $i; $pages = [int]$Matches[4]
        } elseif ($L -match '\[qscale\] book (\d+) npages=(\d+)') {
            $script:pgNpages = [int]$Matches[2]; $actIdx = $i
        } elseif ($L -match '\[prerender\]|\[assets\]|\[finalize\]|\[ckpt\]|warmup (det|rec)') {
            $actIdx = $i
        }
    }
    if ($pages -lt 0) { return -1 }
    $now = Get-Date
    if ($lg.Name -ne $script:pgLog) {
        $script:pgLog = $lg.Name; $script:pgVal = $pages
        $script:pgSince = $now; $script:pgSinceHard = $now; $script:pgNpages = -1
        return 0
    }
    if ($pages -ne $script:pgVal) {
        $script:pgVal = $pages; $script:pgSince = $now; $script:pgSinceHard = $now
        return 0
    }
    $hard = [int]((New-TimeSpan -Start $script:pgSinceHard -End $now).TotalSeconds)
    if ($hard -gt 1800) { return $hard }
    if ($actIdx -gt $progIdx) {
        # 有非报警类的活动行(预渲染/归档/落库) → 流水线还活着, 续期
        $script:pgSince = $now
        return 0
    }
    return [int]((New-TimeSpan -Start $script:pgSince -End $now).TotalSeconds)
}
function CurBook {
    # 从最新日志里取当前书 id([qscale] book <id>)
    $lg = NewestLog
    if (-not $lg) { return 0 }
    $m = Select-String -Path $lg.FullName -Pattern '\[qscale\] book (\d+)' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($m -and $m.Matches.Count -gt 0) { return [int]$m.Matches[0].Groups[1].Value }
    return 0
}
function Alive($procId) {
    if (-not $procId) { return $false }
    # 双通道判活: CIM 与 Get-Process 任一说活就算活
    #   (单独用任一个都会因瞬时异常误判「已死」→ 重复拉起/误杀, 2026-09-29 踩过)
    $p = Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -ErrorAction SilentlyContinue
    if ($p) { return $true }
    return [bool](Get-Process -Id $procId -ErrorAction SilentlyContinue)
}
function KillTree($procId) {
    cmd /c "taskkill /PID $procId /T /F >nul 2>&1"
}
function LoadState {
    if (Test-Path $stateF) {
        try { return (Get-Content $stateF -Raw | ConvertFrom-Json) } catch { }
    }
    return [pscustomobject]@{ kills = @() }
}
function SaveState($st) {
    try { $st | ConvertTo-Json -Depth 4 -Compress | Set-Content -Path $stateF -Encoding UTF8 } catch { }
}
function MemTop {
    $top = $null
    foreach ($x in (Get-Process python -ErrorAction SilentlyContinue)) {
        if (-not $top -or $x.WorkingSet64 -gt $top.WorkingSet64) { $top = $x }
    }
    return $top
}
function SweepOrphans($startedPids) {
    # 2026-09-29: 只清「我们自己启动过的 pipe1」遗下的 spawn 孪生进程(父进程已死)。
    #   这类孤儿用的是 系统自带的 python(不是 ocr-v6-venv), 之前的清场漏掉它们:
    #   75 个孤儿占 10GB 内存 + 5.4GB 显存(显存 7930→2568MiB), 直接把管线拖到跑不动。
    #   ⚠️ 只能在「确认没有 pipe1 存活」时调用: 否则 CIM 快照瞬时不全时会误杀在跑的渲染子进程,
    #   把生产打挂 → 监督器重启 → 再误杀 = 30-60s 相互残杀死循环(2026-09-29 16:3x 实测事故)。
    if (-not $startedPids -or $startedPids.Count -eq 0) { return 0 }
    if (@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match 'stage2_pipe1' }).Count -gt 0) { return 0 }
    $all = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
    $live = @($all.ProcessId)
    $n = 0
    foreach ($x in $all) {
        if ($x.CommandLine -like '*multiprocessing.spawn*' -and $x.CommandLine -match 'parent_pid=(\d+)') {
            $pp = [int]$Matches[1]
            if (($startedPids -contains $pp) -and ($live -notcontains $pp)) {
                Invoke-CimMethod -InputObject $x -MethodName Terminate | Out-Null
                $n++
            }
        }
    }
    return $n
}
function DbgInfo {
    # 诊断: 逐步复现 Pipe1Procs 的每一步, 看哪一步断
    $h = 0; $c = 0; $p = 0; $hp = '-'; $pname = '-'; $err = ''; $rc = '-'
    try { $h = @(Select-String -Path $hist -Pattern 'start pipe1 pid=(\d+)' -ErrorAction SilentlyContinue).Count } catch { }
    try { $c = @(Get-CimInstance Win32_Process -Filter "name='python.exe'" -ErrorAction SilentlyContinue).Count } catch { }
    try { $p = @(Get-Process python -ErrorAction SilentlyContinue).Count } catch { }
    try {
        $mm = Select-String -Path $hist -Pattern '^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| start pipe1 pid=(\d+)' -ErrorAction SilentlyContinue | Select-Object -Last 1
        if ($mm) { $hp = $mm.Matches[0].Groups[2].Value } else { $hp = 'nomatch' }
        if ($hp -ne 'nomatch') {
            $pr = Get-Process -Id ([int]$hp) -ErrorAction SilentlyContinue
            if ($pr) { $pname = $pr.ProcessName } else { $pname = 'notfound' }
        }
    } catch { $err = 'EX:' + $_.Exception.GetType().Name }
    try { $rc = @(Pipe1Procs).Count } catch { $rc = 'EX' }
    return "dbg hist=$h cim=$c ps=$p hp=$hp name=$pname rc=$rc err=$err"
}
function WriteHealth($pid1, $book, $note) {
    $top = MemTop
    $gpu = ""
    try {
        $gpu = (& nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader 2>$null) -join "/"
    } catch { }
    $lg = NewestLog
    $lines = @(
        "time=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
        "pipe1_pid=$pid1",
        "pipe1_alive=$(Alive $pid1)",
        "current_book=$book",
        "newest_log=$(if($lg){$lg.Name}else{'-'})",
        "log_age_s=$(LogAgeSec)",
        "python_top_pid=$(if($top){$top.Id}else{'-'})",
        "python_top_rss_mb=$(if($top){[int]($top.WorkingSet64/1MB)}else{0})",
        "page_stall_s=$($script:pgStallLast)",
        "gpu=$gpu",
        "note=$note"
    )
    try { $lines | Set-Content -Path $health -Encoding UTF8 } catch { }
}

$script:pid1 = 0
$emptyScans = 0
# 2026-10-30 历史事故: 页数停滞检测状态(跨轮保留, 只在本进程内有效)
$script:pgLog = ''
$script:pgVal = -1
$script:pgSince = Get-Date
$script:pgSinceHard = Get-Date
$script:pgNpages = -1
$script:pgStallLast = -1
# 2026-10-30: 心跳计数(每 10 轮 ≈5 分钟写一行, 用于事后定位"静默消失"的最后时刻)
$hb = 0
# 2026-10-15 设计需求「生产完成后自动停，有新工作再拉起」：
#   idleTicks = 连续多少次判定「没有 pending 的 ocr 作业」。达到阈值即自动退出监督器；
#   之后由计划任务 ocr-line-autostart 在出现新作业时把它重新拉起。
$idleTicks = 0
$qpend = Join-Path $Root 'tools\queue_pending.py'
Hist ("supervisor v3.4 start (mem_limit={0}MB 启动闸门+熔断隔离+健康快照)" -f $memLimitMB)
while ($true) {
    # 2026-09-29: 孤儿清扫移到「确认无 pipe1 存活」的启动分支(此处扫会误杀在跑的渲染子进程)
    # 2026-11-14 历史事故: 先把"上一轮的 pid / 它是否还活着"记下来 —— 清零之后就丢了这个信息，
    #   而"我们自己启动的 pipe1 已确认退出"正是跳过启动闸门的依据。
    $prevPid = $script:pid1
    $prevAlive = $false
    if ($prevPid -ne 0) { $prevAlive = [bool](Alive $prevPid) }
    if (-not $prevAlive) { $script:pid1 = 0 }
    # ⚠ 必须 @() 包裹: PowerShell 会把单元素数组拆包成标量, 标量的 .Count 在 -gt 0 判断里为假
    #   → 监督器永远以为「没有 pipe1」(2026-09-29 实测坑, 表现为一直卡在启动闸门)
    $running = @(Pipe1Procs)
    if (-not $running -and $script:pid1 -ne 0) { $running = @([pscustomobject]@{ ProcessId = $script:pid1 }) }

    if ($running.Count -gt 0) {
        $emptyScans = 0
        # 认领已在跑的 pipe1(监督器重启后不认领的话, 重复实例清理会失效)
        if ($script:pid1 -eq 0 -and $running.Count -ge 1) { $script:pid1 = $running[0].ProcessId }
        # 强制单实例: 只保留本监督器记录的 pid, 其余重复实例清掉(两引擎同抢 8GB 显存会互相拖死)
        if ($running.Count -gt 1 -and $script:pid1 -ne 0) {
            foreach ($x in $running) {
                if ($x.ProcessId -ne $script:pid1) {
                    # 复审: 按 PID 再查一次且命令行确实是 stage2_pipe1 才动手(PID 回收/陈旧快照误杀防护)
                    $chk = Get-CimInstance Win32_Process -Filter "ProcessId=$($x.ProcessId)" -ErrorAction SilentlyContinue
                    if ($chk -and $chk.CommandLine -match 'stage2_pipe1') {
                        Hist ("killed duplicate pipe1 pid={0} (保留 {1})" -f $x.ProcessId, $script:pid1)
                        KillTree $x.ProcessId
                    }
                }
            }
            $running = @($running | Where-Object { $_.ProcessId -eq $script:pid1 })
        }
        $book = CurBook
        $top = MemTop
        if ($top -and ($top.WorkingSet64 / 1MB) -gt $memLimitMB) {
            $rssMB = [int]($top.WorkingSet64/1MB)
            Hist ("reaper-mem: python pid={0} RSS={1}MB > {2}MB → taskkill /T (book={3})" -f $top.Id, $rssMB, $memLimitMB, $book)
            $st = LoadState
            $st.kills += ,([pscustomobject]@{ t = (Get-Date -Format 's'); book = $book; why = "mem" })
            $st.kills = @($st.kills | Where-Object { ([datetime]$_.t) -gt (Get-Date).AddHours(-2) })
            SaveState $st
            # 抖动告警
            $recent30 = @($st.kills | Where-Object { ([datetime]$_.t) -gt (Get-Date).AddMinutes(-30) })
            if ($recent30.Count -ge 6) { Attn ("30 分钟内回收 {0} 次(内存), 建议人工检查" -f $recent30.Count) }
            # 同一本书熔断
            if ($book -gt 0) {
                $same = @($st.kills | Where-Object { $_.book -eq $book -and ([datetime]$_.t) -gt (Get-Date).AddHours(-1) })
                if ($same.Count -ge 3) {
                    $out = & $toolPy $qscript $book "auto:3次内存回收" 2>&1 | Out-String
                    Hist ("quarantine book {0} (1h 内被杀 {1} 次) → {2}" -f $book, $same.Count, $out.Trim())
                    Attn ("书 {0} 已隔离(反复撑爆内存); 请人工确认是否需要单独处理" -f $book)
                }
            }
            foreach ($x in $running) { KillTree $x.ProcessId }
            $script:pid1 = 0
            WriteHealth 0 $book "reaper-mem kill"
            Start-Sleep -Seconds 12
            continue
        }
        $stale = LogAgeSec
        # 2026-10-30 历史事故: 除"日志不更新"外, 还要认「日志在刷但页数不涨」的僵死
        $pg = PagesStall
        $script:pgStallLast = $pg
        # 阈值按当前书页数放宽: 大书预渲染本来就慢(987 页实测 3.7 分钟), 不能按小书的尺子量
        $pgLimit = 360
        if ($script:pgNpages -gt 1000) { $pgLimit = 1080 }
        elseif ($script:pgNpages -gt 600) { $pgLimit = 720 }
        elseif ($book -le 0) { $pgLimit = 420 }
        $why = ''
        if ($stale -gt 300) { $why = "日志 ${stale}s 未更新" }
        elseif ($pg -ge $pgLimit) { $why = "页数 ${pg}s 未增长(book=$book)" }
        if ($why) {
            Hist ("reaper: pipe1 pid={0} {1} → taskkill /T (book={2})" -f $running[0].ProcessId, $why, $book)
            $st = LoadState
            $st.kills += ,([pscustomobject]@{ t = (Get-Date -Format 's'); book = $book; why = "stall" })
            $st.kills = @($st.kills | Where-Object { ([datetime]$_.t) -gt (Get-Date).AddHours(-2) })
            SaveState $st
            # 2026-10-01 修复: **卡死路径原先完全没有隔离** —— 只有内存路径会隔离,
            # 所以"每轮都在同一本书上死锁"的书会被无限重排(book 43307 一天被杀 3 次,
            # 节点 book 12067 重跑 5 轮 / 19.7h)。这里按同一本书的累计击杀数分级处置:
            #   >=3 次 → 丢队尾(priority=-1000), 让别的书先做
            #   >=6 次 → 直接判失败并摘除队列(避免继续烧 GPU)
            if ($book -gt 0) {
                $same = @($st.kills | Where-Object { $_.book -eq $book -and ([datetime]$_.t) -gt (Get-Date).AddHours(-1) })
                if ($same.Count -ge 6) {
                    $out = & $toolPy $demote $book --mode fail --reason "auto:6次卡死回收" 2>&1 | Out-String
                    Hist ("reaper-stall: book {0} 1h 内被杀 {1} 次 → 判失败并摘除队列: {2}" -f $book, $same.Count, $out.Trim())
                    Attn ("书 {0} 反复卡死(1h 内 {1} 次) → 已判失败, 请人工复查" -f $book, $same.Count)
                } elseif ($same.Count -ge 3) {
                    $out = & $toolPy $demote $book --mode tail --reason "auto:3次卡死回收" 2>&1 | Out-String
                    Hist ("reaper-stall: book {0} 1h 内被杀 {1} 次 → 丢队尾: {2}" -f $book, $same.Count, $out.Trim())
                    Attn ("书 {0} 反复卡死(1h 内 {1} 次) → 已丢队尾, 先做别的书" -f $book, $same.Count)
                }
            }
            foreach ($x in $running) { KillTree $x.ProcessId }
            $script:pid1 = 0
            WriteHealth 0 $book "reaper stall kill"
            Start-Sleep -Seconds 12
            continue
        }
        WriteHealth $running[0].ProcessId $book "running"
        # 2026-10-30: 心跳 —— 静默消失时靠它定位"死前最后时刻/最后状态"
        $hb++
        if ($hb % 10 -eq 0) {
            Hist ("heartbeat pid={0} book={1} pages_stall={2}s npages={3} log_age={4}s" -f `
                  $running[0].ProcessId, $book, $pg, $script:pgNpages, (LogAgeSec))
        }
        Start-Sleep -Seconds 30
        continue
    }

    # ---- 启动闸门: 连续两次扫描为空(间隔≥25s) + 日志 60s 内没动过 ----
    #   (不再把日志 mtime 当「必须陈旧」的硬条件 —— 已停运行的旧日志仍可能被孤儿句柄 touch;
    #    但反过来「日志很新鲜」是强证据: 说明有东西在跑, 此时绝不启动第二份)
    #
    # 2026-11-14 历史事故 修法: 若跑完自己那批书的 pipe1 **已确认退出**、最新日志结尾是收尾行
    #   (`总耗时:` / `队列为空`)、且仍有 pending 作业 ⇒ 直接跳过闸门立刻拉起新 run。
    #   事故: 11-14 17:56:30 上一轮正常结束，但日志仍然"新鲜"(57s)，监督器多等了 ~1.5 分钟才肯启动。
    $pendOcr = -1
    try { $pendOcr = [int](& $py $qpend 'ocr' 2>$null | Select-Object -Last 1) } catch { $pendOcr = -1 }
    $bypassGate = ShouldBypassStartGate -PrevPid $prevPid -PrevAlive $prevAlive `
                                        -Pipe1Count $running.Count -LogAgeSec ([int](LogAgeSec)) `
                                        -LogPath (NewestLog) -Pending $pendOcr
    if ($bypassGate) {
        Hist ("start gate bypass: 上一轮 pipe1(pid={0}) 已正常结束且仍有 {1} 本待处理 → 立即拉起" -f $prevPid, $pendOcr)
        $emptyScans = 2
    }
    else {
        if ((LogAgeSec) -lt 60) {
            $emptyScans = 0
            WriteHealth $script:pid1 0 (("start gate: 日志 {0}s 前刚写过 → 判定在跑 | " -f (LogAgeSec)) + (DbgInfo))
            Start-Sleep -Seconds 25
            continue
        }
        $emptyScans++
        if ($emptyScans -lt 2) {
            WriteHealth $script:pid1 0 ("start gate: emptyScans=$emptyScans")
            Start-Sleep -Seconds 25
            continue
        }
    }
    # ---- 2026-10-15 自动停机判定（设计需求「生产完成后自动停」）----
    #   判据用**队列里 status='pending' 的 ocr 作业数**，不用进程：
    #   进程是保活手段自己造出来的，用进程判定会永远为真（同类教训见 历史事故）。
    #   必须用 queue_pending.py 带 books.status='pending' 的 JOIN —— 队列里有大量指向
    #   done/failed 的死行（实测 ocr 队列 22 行而 pending 仅 0 本），只看行数会把"没活"误判成"有活"。
    # 2026-11-14 历史事故: $pendOcr 已在上面的启动闸门前算过（bypass 判定要用），这里直接复用，
    #   不再重复调用 python（每轮省一次子进程启动）。
    if ($pendOcr -eq 0) {
        $idleTicks++
        Hist ("idle: 无 pending ocr 作业（第 {0} 次）→ 不启动 pipe1" -f $idleTicks)
        if ($idleTicks -ge 3) {
            Hist "idle: 连续 3 次无 pending ocr 作业 → 监督器自动退出（有新作业时由计划任务 ocr-line-autostart 重新拉起）"
            WriteHealth 0 0 "auto-stop: no pending ocr work"
            break
        }
        Start-Sleep -Seconds 30
        continue
    }
    if ($pendOcr -gt 0) { $idleTicks = 0 }

    # 确认无 pipe1 存活 → 此时清孤儿是安全的
    $st0 = LoadState
    $orphN = SweepOrphans @($st0.started)
    if ($orphN -gt 0) { Hist ("sweep orphans: 清理 {0} 个遗留 spawn 子进程" -f $orphN) }

    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $out = Join-Path $logDir ("pipe1-prod-{0}.log" -f $stamp)
    $err = Join-Path $logDir ("pipe1-prod-{0}.err" -f $stamp)
    if ($capi) { $env:PATH = "$capi;" + $env:PATH }
    # 2026-10-01 迁移: 强制引擎从工作区副本加载（stage2_pipe1.py 默认仍是 <pkg>\tools）
    $env:V6_TOOLS_DIR = Join-Path $Root "src\engine"
    $env:V6_ENGINE_PATH = Join-Path $env:V6_TOOLS_DIR "v6fp16_engine.py"
    $env:V6_PRECISION = "fp32"
    # 2026-11-09 (历史事故/历史事故, 用户特许「fp16 的 rec + fp32 的 det」):
    #   det 保持 FP32（精度损失与速度倒退都在 det 的 FP16 上），rec 改 FP16。
    #   干净实测 64 页: 3.023 → 4.538 页/s (+50.1%)，CER_miss/bag 与全 FP32 完全一致，
    #   60/64 页逐字相同（字符变化 0.008%）。
    #   回滚: 删除本行 → rec 回到 V6_PRECISION 的 fp32，无需改代码。
    $env:V6_REC_PRECISION = "fp16"
    $env:V6_CUDNN_SEARCH = "heuristic"
    $env:V6_BATCH_TIER = "1"
    # 2026-11-09 (历史事故): rec 输入批维改为"精确补齐"(pad_b = n_real), 不再给补零行付算力。
    # 干净实测: CER 语料 64 页 +3.8%(64/64 页逐字相同) / 产线硬书 66480 30 页 +2.9%(30/30 相同)。
    # 回滚: 删除本行即可(引擎默认 tier = 原行为), 不需改代码。
    $env:V6_REC_PAD = "exact"
    $env:V6_QSTATS = "1"
    $env:V6_QUEUE_SCALE = "1.4"
    $env:V6_BIG_BOOK_PAGES = "1200"
    $env:V6_BIG_BOOK_SCALE = "0.5"
    # 2026-10-02 实测(book 40877 / scale 3.0 / 400 页, 三次基线 3.131/3.065/3.113 → 均值 3.103, σ≈0.9%):
    #   在途深度 48/64 → 128/192: 3.216 页/s = +3.6%(≈3σ, 统计显著); 显存不变(3053MiB), 输出 100% 一致。
    #   P4 已 GPU 饱和(util 94.5% / 满频 1070MHz / 76% 功耗墙), 所以只能拿到这几个百分点。
    # 2026-11-09 (历史事故, 决定「增加 cpu 的页供给和队列深度，比如增加 cpu 并行线程数」):
    #   rec 改 FP16 后 GPU 利用率从 ~70% 掉到 ~59-61%（GPU 不再是瓶颈），故加大 CPU 侧供给与在途深度。
    #   回滚: 改回 128 / 192 / 8 / 1.0 四行即可（见本段末尾注释）。
    $env:V6_REC_PENDING_MAX = "200"
    $env:V6_DET_PENDING_MAX = "320"
    $env:V6_REC_ARGMAX = "1"
    $env:V6_ARGMAX_MIN_BATCH = "0"
    $env:V6_REC_ARGMAX_ONNX = (Join-Path $Root "models
ec_fp16_argmax_v2.onnx")
    $env:V6_CPU_STAGE_THREADS = "8"
    $env:V6_PRERENDER_TAIL = "400"
    $env:V6_PRERENDER_IGNORE_RENDERED_DONE = "0"
    $env:V6_RENDER_POOL = "0"
    $env:V6_RENDER_POOL_MEM_MB = "15000"
    $env:V6_RENDER_POOL_WINDOW = "32"
    $env:V6_RENDER_POOL_SIZE = "8"
    # 回滚值(2026-11-09 前): V6_QUEUE_SCALE=1.0, V6_REC_PENDING_MAX=128, V6_DET_PENDING_MAX=192, V6_CPU_STAGE_THREADS=8
    # 2026-10-15 决定「mem_budget=8192MB 按 16G 走」。
    # 8192 是**已摘除的 P4(8GB)** 时代值；本机现为 Tesla V100-SXM2-16GB（nvidia-smi 报 16384 MiB）。
    # 取 15000 而非 16384：留约 1.4GB 余量给 CUDA 上下文/显存碎片，
    # 否则预算允许的在途深度可能超过真实显存 → OOM → 被显存看门狗 taskkill，反而白跑一轮。
    # 改前基线（8192MB，2026-10-15 15:56 那次生产）：5 本 / 697 页 / 248s / 2.81 页/s。
    $env:V6_MEM_BUDGET_MB = "15000"
    $env:V6_MEM_WAIT_S = "180"
    $env:V6_MEM_FACTOR = "3"
    $env:V6_ASSETS = "1"
    $env:V6_ARENA_SAME_REQ = "1"
    try {
        $proc = Start-Process -FilePath $py -ArgumentList @("stage2_pipe1.py") -WorkingDirectory $cwd `
                    -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
        $script:pid1 = $proc.Id
        $emptyScans = 0
        Hist ("start pipe1 pid={0} out={1}" -f $proc.Id, $out)
        $st3 = LoadState
        if (-not $st3.started) { $st3 | Add-Member -NotePropertyName started -NotePropertyValue @() -Force }
        $st3.started = @(@($st3.started) + $proc.Id | Select-Object -Last 60)
        SaveState $st3
        WriteHealth $proc.Id 0 "just started"
    } catch {
        Hist ("start 失败: {0}" -f $_)
    }
    Start-Sleep -Seconds 30
}

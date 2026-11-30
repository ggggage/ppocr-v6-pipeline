# 运维

## 1. 启停

```powershell
# 启动看守器（单实例；会自动拉起流水线）
powershell -ExecutionPolicy Bypass -File runtime\ocr_supervisor.ps1

# 全停（必须先杀看守器，否则 30 秒内流水线会被拉回）
powershell -ExecutionPolicy Bypass -File runtime\stop-all.ps1

# 健康快照
Get-Content (Join-Path $env:KB_DST '_work\logs\pipeline-health.txt')
```

## 2. 健康快照字段

| 字段 | 正常值 | 异常含义 |
|---|---|---|
| `pipe1_alive` | `True` | `False` 且 `note=auto-stop` 表示看守器判定无活 |
| `log_age_s` | 0–10 | 持续 >120 且 `page_stall_s` 上升 = 卡死 |
| `page_stall_s` | 0 | 持续上升 = 日志在刷但页面不产出 |
| `python_top_rss_mb` | < 15000 | 逼近 `OCR_MEM_LIMIT_MB` = 有页面积压 |
| `gpu` | 60–95% | 0% 且进程存活 = 上游被堵 |

## 3. 看守器行为

| 机制 | 触发条件 | 动作 |
|---|---|---|
| 单实例 | 命名互斥体被占用 | 第二实例退出 |
| 重复实例清理 | 发现 >1 个 pipe1 | 按 pid 复查命令行后终止多余 |
| 内存看门狗 | RSS > `OCR_MEM_LIMIT_MB` | `taskkill /T`，12 s 后重启 |
| 卡死判定 | 日志不更新或页数不增长超阈值 | 同上 |
| 熔断隔离 | 同书 1 小时内被杀 ≥3 次 | `priority=-5000` 并写 `NEEDS-ATTENTION.txt` |
| 启动闸门 | 无 pipe1 且有 pending | 见 §4 |
| 自动停机 | 连续 3 次无 pending | 看守器退出 |

## 4. 启动闸门与轮次空转

流水线跑完一批书会正常退出，日志停在收尾行且 60 s 内仍"新鲜"。仅按日志时效判活会误判为仍在运行，
实测空转中位 108 s、最长 6169 s；抢救（salvage）后需等卡死超时才被杀，平均 330 s。

现行两项修正：

| 修正 | 规则 | 实测 |
|---|---|---|
| 启动闸门 bypass | 无 pipe1 + 有 pending + 日志静默 ≥20 s ⇒ 立即启动 | 25–53 s |
| 抢救后立即退出 | 结账并重排后 `os._exit(0)`，不等看门狗 | 0.7 s |

## 5. 缺页处理

整本页数不足时：重新入队、本轮队尾重跑（上限 `V6_SHORT_RETRY_MAX`，默认 2）；
仍不足则按实收落库并打 `salvaged_short_N` 标签。

每本完成时输出哨兵行：

```
[diag] book <id> 哨兵: expected=<n> received=<m> err=None
```

`expected != received` 即缺页。批量巡检：

```powershell
Select-String -Path <logs>\pipe1-prod-*.log -Pattern '哨兵' |
  Where-Object { $_.Line -notmatch 'expected=(\d+) received=\1' }
```

## 6. 计划任务

```powershell
schtasks /create /tn "ocr-line-autostart" /sc minute /mo 3 /tr ^
  "powershell -NoProfile -ExecutionPolicy Bypass -File <pkg>\runtime\ocr_autostart.ps1" /f
```

`ocr_autostart.ps1` 仅在「有 pending 且无看守器运行」时启动。不要用计划任务直接启动流水线，
会与看守器的单实例检查冲突。

## 7. 孤儿书（pending 但无 queue 行）

判活使用 `queue JOIN books`，因此 `books.status='pending'` 而 `queue` 无对应行的书永远不会被处理，
看守器同时会因 pending=0 而自动停机。症状：`books` 里 pending=1，流水线却已停。

处置：补一行队列记录后重启。

```sql
insert into queue(book_id, stage, priority, attempts, next_at)
values(<id>, 'ocr', 1, 0, 0);
```

回滚：`delete from queue where book_id=<id>;`

巡检：§1 的两条 SQL 计数不相等即存在孤儿书。

## 8. 日志

| 文件 | 内容 |
|---|---|
| `_work\logs\pipe1-prod-<ts>.log` | 单轮流水线日志（进度、哨兵、重试、错误） |
| `_work\logs\pipe1-prod-history.log` | 看守器事件流（启动、终止、隔离、空转） |
| `_work\logs\pipeline-health.txt` | 每轮覆盖写的健康快照 |
| `_work\logs\NEEDS-ATTENTION.txt` | 需人工介入的事件 |

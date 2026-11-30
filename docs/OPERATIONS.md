# 运维

## 1. 启停

```powershell
# 启动看守器（会自动拉起流水线；只允许一个实例）
powershell -ExecutionPolicy Bypass -File runtime\ocr_supervisor.ps1

# 全停（先杀看守器，否则它 30 秒内会把流水线拉回来）
powershell -ExecutionPolicy Bypass -File runtime\stop-all.ps1

# 健康快照（一行一条命令）
Get-Content (Join-Path $env:KB_DST '_work\logs\pipeline-health.txt')
```

`pipeline-health.txt` 字段：`pipe1_pid` / `pipe1_alive` / `current_book` / `log_age_s` /
`page_stall_s` / `python_top_rss_mb` / `gpu` / `note`。

## 2. 看守器做了什么

| 机制 | 触发 | 动作 |
|---|---|---|
| 单实例 | 命名互斥体 | 第二个实例直接退出 |
| 重复实例清理 | 发现 >1 个 pipe1 | 按 pid 复查命令行后杀多余 |
| 内存看门狗 | 单进程 RSS > `OCR_MEM_LIMIT_MB` | `taskkill /T`，12 s 后重启 |
| 卡死判定 | 日志不更新 或 页数不涨超阈值 | 同上 |
| 熔断隔离 | 同一本书 1 小时内被杀 ≥3 次 | 隔离该书（priority=-5000）并告警 |
| 启动闸门 | 无 pipe1 且有 pending | 见 §3 |
| 自动停机 | 连续 3 次无 pending | 看守器退出，交计划任务按需拉起 |

## 3. 轮次之间的空转（我们踩过两次）

流水线跑完一批书会**正常退出**，此时日志停在收尾行、60 秒内仍然"新鲜"。
早期看守器只看「日志 60s 内是否被写过」就判「还在跑」，于是白等：

- 中位空转 **108 秒**（215 次统计），最长 6,169 秒；
- 每次 salvage 之后更糟：要等卡死超时（360–720 s）才 kill，平均 **330 秒**。

现在两条修正（都已单测）：

1. `ocr_line_liveness.ps1::ShouldBypassStartGate`：**没有 pipe1 进程 + 有 pending + 日志静默 ≥20s**
   ⇒ 立即拉起（实测 25–53 秒，原来是 108 秒）；
2. 抢救结账后**流水线自己 `os._exit(0)`**，不等看守器 kill（实测 0.7 秒，原来 330 秒）。

> 这类"看着像在跑、其实在空转"的问题，光看进程列表发现不了，必须看**产出是否在增长**。

## 4. 缺页与重试

| 情况 | 处理 |
|---|---|
| 整本页数不足 | `[retry]` 重新入队并在本轮队尾立刻重跑（默认上限 2 次） |
| 重跑仍不足 | 按实收落库，`tags=salvaged_short_N`，留给人工 |
| 渲染失败 | 该页记空，整本照样过哨兵；页数对不上就触发重跑 |

**每本书完成时都会打一行哨兵**：

```
[diag] book <id> 哨兵: expected=853 received=853 err=None
```

`expected != received` 就是缺页。批量巡检：

```powershell
Select-String -Path <logs>\pipe1-prod-*.log -Pattern '哨兵' |
  Where-Object { $_.Line -notmatch 'expected=(\d+) received=\1' }
```

## 5. 计划任务（自启）

想要"开机即跑、跑完自停"：

```powershell
schtasks /create /tn "ocr-line-autostart" /sc minute /mo 3 /tr ^
  "powershell -NoProfile -ExecutionPolicy Bypass -File <pkg>\runtime\ocr_autostart.ps1" /f
```

`ocr_autostart.ps1` 的逻辑很简单：有 pending 且没有看守器在跑，才启动。
**不要**用分钟级任务直接起流水线——会和看守器的单实例检查打架。

## 6. 一个真实事故：整库只剩一本没跑

流水线全部跑完、`pending` 只剩 1 本，但看守器 19:31 判定「无 pending」自动停机了。
原因：那本书 `books.status='pending'`，但 `queue` 表里**没有对应行**，
而看守器的判活是 `queue JOIN books`。

处置：写一条 `INSERT INTO queue(book_id, stage, priority, attempts, next_at)` 把它捡回来，
重启后 111 秒跑完（853 页）。

**教训**：判断"还有没有活"必须**双向核对**：

```sql
select count(*) from books where status='pending';                     -- 应该等于
select count(*) from books b join queue q on q.book_id=b.id
 where b.status='pending';                                            -- 这个
```

不相等就说明有书卡在库外。建议把这条检查做进日常巡检。

## 7. 日志

| 文件 | 内容 |
|---|---|
| `_work\logs\pipe1-prod-<ts>.log` | 每轮流水线日志（进度、哨兵、重试、错误） |
| `_work\logs\pipe1-prod-history.log` | 看守器视角的事件流（启动/杀/隔离/空转） |
| `_work\logs\pipeline-health.txt` | 每次轮询覆盖写的健康快照 |
| `_work\logs\NEEDS-ATTENTION.txt` | 需要人看的事件（反复被杀等） |

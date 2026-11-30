# 排错

## 1. 先确认是否在产出

```powershell
Get-Content (Join-Path $env:KB_DST '_work\logs\pipeline-health.txt')
```

| 现象 | 判断 | 处理 |
|---|---|---|
| `pipe1_alive=False` + `note=auto-stop` | 看守器认为无活 | 核对 `books`/`queue` 双向 pending（[OPERATIONS](OPERATIONS.md) §7） |
| `log_age_s>120` 且 `page_stall_s` 上升 | 卡死 | 看日志末尾；`stop-all` 后重启 |
| `python_top_rss_mb` 接近上限 | 内存积压 | 降 `V6_QUEUE_SCALE`；查是否有超大页 |
| `gpu=0%` 而进程存活 | 上游堵 | 查渲染速度与磁盘 IO |

## 2. GPU

**占用率 80%，其余在做什么？**
分两部分：① 调用之间的空隙（并集口径约 7%，集中在 det→rec 交接）；② 调用内部但 kernel 未运行的时间
（H2D 拷贝、会话 setup、stream 同步）。实测 H2D 仅 2.7 ms/批（rec）。

**首次推理耗时 20 秒。**
cudnn 为新批宽做算法选择。确认 `V6_CUDNN_SEARCH=heuristic`；设为 `EXHAUSTIVE` 时每次新宽度都会搜索。

**CUDA provider 不可用，退回 CPU。**
需安装 `onnxruntime-gpu`（非 `onnxruntime`），CUDA/cuDNN 版本匹配；Windows 上常需把
`onnxruntime\capi` 前置进 `PATH`（设 `ORT_CAPI`）。

**显存需求。**
det 960×960 + rec 24×3×48×960 峰值约 5–6 GB；1500 页级图书叠加队列放大可达 15 GB。
用 `V6_RENDER_MAX_PX` 与 `V6_BIG_BOOK_SCALE` 约束。

## 3. 内存

RSS 涨到 20 GB 后被终止，按序检查：
1. 各级队列是否都有 `maxsize`；
2. `V6_QUEUE_SCALE` 是否过大；
3. 是否存在未被 `V6_RENDER_MAX_PX` 限制的超大页。

## 4. 缺页

**某书 `received < expected`，重跑后正常。**
设计预期行为。反复失败时查看 `[salvage]` 行：低于 `MIN_FRAC` 通常表示该 PDF 存在大量坏页或渲染失败。

**找出所有缺页书：** 见 [OPERATIONS](OPERATIONS.md) §5 的哨兵巡检命令。

## 5. PowerShell

**首行报 `CommandNotFoundException`，内容看似乱码。**
`.ps1` 为双 BOM（`EF BB BF EF BB BF`），PS 5.1 会把首行当命令执行。
修复：读取用 `utf-8-sig` 并 `lstrip('\ufeff')`，写入用 `utf-8-sig`。
注意 `Parser::ParseFile` 对双 BOM 不报错，需直接检查前 4 字节。

**看守器不启动流水线。**
查 `pipe1-prod-history.log` 的 `start gate` 行：日志 60 s 内被写过、连续扫描不足 2 次、或 `pending=0`。

## 6. 数据库

**`queue` 有行但书早已 `done`。** 正常残留；判活必须 `JOIN books` 过滤 `status='pending'`。

**重跑某本。**

```sql
update books set status='pending', error=null where id=?;
-- 并确认 queue 有对应行，必要时 insert
```

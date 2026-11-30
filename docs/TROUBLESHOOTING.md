# 排错

## 1. 一眼看穿「有没有在干活」

```powershell
Get-Content (Join-Path $env:KB_DST '_work\logs\pipeline-health.txt')
```

| 现象 | 含义 | 处理 |
|---|---|---|
| `pipe1_alive=False` 且 `note=auto-stop` | 看守器认为没活了 | 核对 §6 的双向 pending 检查 |
| `log_age_s` 持续 >120 且 `page_stall_s` 上涨 | 卡住了 | 看日志最后 50 行；必要时 `stop-all` 后重启 |
| `python_top_rss_mb` 接近 `OCR_MEM_LIMIT_MB` | 内存顶到上限 | 降 `V6_QUEUE_SCALE`，或查是否遇到巨页 |
| `gpu=0%` 但进程在跑 | GPU 没活干 | 看队列是否被上游堵住（渲染慢/磁盘慢） |

## 2. GPU 相关

**Q: `nvidia-smi` 显示 GPU 只有 80%，剩下 20% 在干嘛？**
A: 拆开看是两类：① 调用之间的空隙（并集口径约 7%，集中在 det→rec 交接）；
② 调用内部但 kernel 没跑的时间（H2D 拷贝、会话 setup、stream 同步）。
实测 H2D 只有 2.7 ms/批（rec），**不是主要瓶颈**；想再快只能减少批间等待（det 批处理、rec 跨页合批）。

**Q: 第一次跑特别慢，第一页要 20 秒。**
A: cudnn 在为新 batch 宽度做算法选择。确认 `V6_CUDNN_SEARCH=heuristic`；
若仍是秒级，检查是否被设成 `EXHAUSTIVE`。

**Q: `onnxruntime` 报 CUDA provider 不可用，退回 CPU。**
A: 装 `onnxruntime-gpu`（不是 `onnxruntime`），并确保 CUDA/cuDNN 版本匹配；
Windows 上常需要把 `onnxruntime\capi` 目录前置进 `PATH`（设 `ORT_CAPI`）。

**Q: 显存 16 GB 够吗？**
A: det 960×960 + rec 24×3×48×960 的峰值约 5–6 GB；遇到 1,500 页巨书、队列放大后会到 15 GB。
用 `V6_RENDER_MAX_PX` 与 `V6_BIG_BOOK_SCALE` 兜住。

## 3. 内存

**Q: 进程 RSS 涨到 20 GB 被杀。**
A: 典型原因是**队列无界**或**整本页图在内存里堆着**。检查：
1. 各队列是否都有 `maxsize`；
2. `V6_QUEUE_SCALE` 是否被调得过大（>1.5 在有界队列不严时会炸）；
3. 是否有超大页（>5000 px）没被 `V6_RENDER_MAX_PX` 限住。

## 4. 缺页

**Q: 某本书 `received < expected`，但重跑后就好了。**
A: 这就是设计预期——「缺页就重跑」。若反复失败，看日志里 `[salvage]` 行：
低于 `MIN_FRAC` 通常意味着该 PDF 有大量坏页或渲染失败，需要单独处理。

**Q: 怎么一键找出所有缺页书？**
A: 见 [OPERATIONS.md](OPERATIONS.md) §4 的哨兵巡检命令。

## 5. PowerShell 相关

**Q: 脚本报 `CommandNotFoundException`，第一行看起来是乱码。**
A: `.ps1` 被写成了**双 BOM**（`EF BB BF EF BB BF`）。PS 5.1 会把第一行当命令执行。
修复：读时 `utf-8-sig` 并 `lstrip('\ufeff')`，写时 `utf-8-sig`。注意
`Parser::ParseFile` 对双 BOM **不会报错**，必须直接查前 4 字节。

**Q: 看守器一直不启动流水线。**
A: 看 `pipe1-prod-history.log` 里的 `start gate` 行，通常有三种：
① 日志 60 s 内被写过（判"在跑"）；② 连续扫描未满 2 次；③ `pending=0`。

## 6. 数据库

**Q: `queue` 里有行但书早就 `done` 了。**
A: 正常现象（历史残留）。判活一定要 `JOIN books` 过滤 `status='pending'`。

**Q: 想重跑某本。**
A: `update books set status='pending', error=null where id=?` 并确认 queue 行存在；
或直接 `insert into queue(...) values(...)`。

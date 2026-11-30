# 架构

## 1. 数据模型（SQLite：`data/kb.db`）

| 表 | 作用 | 关键列 |
|---|---|---|
| `books` | 一本书一行 | `id`, `hash`(唯一键), `path`, `status`, `pages`, `text_class`, `error`, `tags` |
| `queue` | 待处理作业 | `book_id`, `stage`, `priority`, `attempts`, `next_at` |
| `chunks` | P3/P4 用的切块（本仓库不含 P3/P4 实现） | `book_id`, `seq`, `text` |

`status` 取值：`pending` / `done` / `failed` / `excluded` / `skip`。

**判活判据必须用 `queue JOIN books(status='pending')`**，不能只看某一侧：
队列里会残留指向 `done/failed` 的死行；反过来 `books.status='pending'` 也可能丢失 `queue` 行
（我们真实遇到过一次：整个库只剩 1 本 pending、但它在 queue 里没有行，看守器据此判定「生产完成」
并自动停机，那本书永远不会被处理）。见 `docs/OPERATIONS.md` §6。

## 2. P0：扫描入库

`stage0_scan.py`
- 递归遍历 `KB_SRC`，按扩展名分流：可直接抽文本 / 需要 OCR / 需先转换 / 排除。
- 以**文件 hash** 为唯一键（`ON CONFLICT(hash) DO UPDATE`），重扫幂等。
- 按体积升序入队（`priority DESC, size ASC`）：小书先跑完，能最快看到产出。
- 记录 `pages`（PDF 用 pypdfium2 数页），供后续估算与超时分档。

## 3. P1：直接抽文本

`stage1_text.py` 只处理 epub/docx/html/txt 等，用 pandoc/bs4 抽正文，命中即 `done`，
不进 OCR——OCR 是最后手段，能直抽的一律不 OCR。

## 4. P2：OCR 流水线（核心）

`stage2_pipe1.py` 是**无锁流水线**，每级一组线程 + 有界队列：

| 级 | 线程数 | 队列（容量 × 放大系数 `Q_SCALE`） | 说明 |
|---|---:|---|---|
| 渲染 | 8（crew） | `bufq` 160 | pypdfium2 出图；超大页按 `V6_RENDER_MAX_PX` 限像素 |
| det 预处理 | 8 | `det_in_q` 128 | cv2 resize/normalize |
| det（GPU） | 1 | `det_out_q` 128 | FP32，`limit_side_len=960` |
| 后处理 + 裁剪 | 8 | `crop_q` 32 | 框解析、按框裁图 |
| rec 预处理 | 8 | `rec_in_q` 48 | 逐行 resize 到 h=48，宽按 32 对齐 |
| rec（GPU） | 1 | `rec_out_q` 16 | FP16，批 24，argmax 输出 |
| 解码 + 落盘 | 8 | — | CTC 贪心解码，逐页写 txt |

**为什么每级都要有界队列**：没有界队列会在「某级变慢」时把整本页图堆在内存里，
最终 20+ GB RSS 被内存看门狗打死（我们被打死过两次，最长一次丢了 117 页）。

**页级断点**：每页 OCR 结果写入 `<hash>.jsonl` 并 `flush+fsync`；整本成功才删台账、写 `.txt`、落 `done`。
崩溃重启时 `checkpoint.recover_stale()` 丢弃半本并重新入队——宁可重跑，不留半成品。

## 5. 引擎（`src/engine/v6fp16_engine.py`）

- det：PP-OCRv6 medium，**FP32**（FP16 的 det 实测精度降 0.47pp、速度反而慢 2.6%）。
- rec：PP-OCRv6 medium，**FP16**（相对 FP32 +50%，逐字差异 0.008%）。
- rec 输出用**改造过的 argmax 模型**：直接吐 `(idx, val)` 而不是 187 MB 的 logits，
  省掉每次 D2H，rec 阶段约 **2 倍**（这是全套优化里最划算的一项）。
- 批大小 24、`padding=exact`（按 `n_real` 精确补齐，不给补零行付算力）。
- `cudnn_conv_algo_search=HEURISTIC`：**不要用 EXHAUSTIVE**——每遇到新 batch 宽度会做算法搜索，
  实测单次 5–10 秒，会伪装成「机器很慢」。

## 6. 看守器（`runtime/ocr_supervisor.ps1`）

职责与顺序（顺序是关键，杀错会导致 30–60s 互相残杀死循环）：

1. 命名互斥体保证单实例；记忆自己启动的 pid。
2. 每 30 s 一轮：判活 → 内存看门狗 → 卡死判定 → 写健康快照。
3. 活着的 pipe1 不止一个时，按 pid 复查命令行再杀重复实例。
4. 判定「没有 pipe1」后：先算 `pending`，再决定启动闸门（见下）。
5. 启动闸门：默认要「日志 60s 未更新 + 连续两次扫描为空」；
   但若**没有 pipe1 进程 + 有 pending + 日志已静默 ≥20s**，直接拉起
   （`runtime/ocr_line_liveness.ps1` 的 `ShouldBypassStartGate`，可单测）。

## 7. 失败处置链

```
单页失败 → 页级重试（引擎内）
整本页数不足 → [retry] 重新入队，本轮队尾立刻重跑（最多 N 次）
仍不足     → 按实收落库 + tags=salvaged_short_N（人工补页）
反复被杀   → 1 小时内 ≥3 次 → 隔离（priority=-5000）并告警
内存超限   → 立刻 taskkill /T，交回看守器重启
```

「缺页直接重跑」是刻意选择：宁可多花 20% 机时，也不让知识库里出现半本书。

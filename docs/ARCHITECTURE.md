# 架构

## 1. 数据模型（SQLite：`data/kb.db`）

| 表 | 主键 | 关键列 |
|---|---|---|
| `books` | `id`；`hash` 唯一 | `path` `status` `pages` `text_class` `error` `tags` |
| `queue` | `id` | `book_id` `stage` `priority` `attempts` `next_at` |
| `chunks` | (`book_id`,`seq`) | `text`（P3/P4 使用，本仓库不含实现） |

`books.status`：`pending` / `done` / `failed` / `excluded` / `skip`。

**判活必须双向核对。** `queue` 会残留指向 `done/failed` 的死行；`books.status='pending'` 也可能没有 `queue` 行。
只看任一侧都会误判（曾导致整库剩 1 本时判定"完成"并自动停机）：

```sql
select count(*) from books where status='pending';
select count(*) from books b join queue q on q.book_id=b.id where b.status='pending';
```

两值必须相等。

## 2. P0 扫描

`stage0_scan.py`
- 递归遍历 `KB_SRC`，按扩展名分流：可直抽文本 / 需 OCR / 需转换 / 排除。
- 以文件 `hash` 为唯一键（`ON CONFLICT(hash) DO UPDATE`），重扫幂等。
- 入队排序 `priority DESC, size ASC`：小书先出结果。
- 记录 `pages`（pypdfium2 数页），供超时分档使用。

## 3. P1 直抽文本

`stage1_text.py` 处理 epub/docx/html/txt 等，命中即 `done`，不进入 OCR 队列。

## 4. P2 OCR 流水线

`stage2_pipe1.py`：每级一组线程 + 有界队列，无全局锁。

| 级 | 线程 | 队列（容量 × `V6_QUEUE_SCALE`） | 说明 |
|---|---:|---|---|
| 渲染 | 8 | `bufq` 160 | pypdfium2；长边受 `V6_RENDER_MAX_PX` 限制 |
| det 预处理 | 8 | `det_in_q` 128 | cv2 resize/normalize |
| det（GPU） | 1 | `det_out_q` 128 | FP32, `limit_side_len=960` |
| 后处理 + 裁剪 | 8 | `crop_q` 32 | 框解析、按框裁图 |
| rec 预处理 | 8 | `rec_in_q` 48 | 逐行 resize 至 h=48，宽 32 对齐 |
| rec（GPU） | 1 | `rec_out_q` 16 | FP16，批 24，argmax 输出 |
| 解码 + 落盘 | 8 | — | CTC 贪心解码，逐页写 txt |

队列必须有界：无界时单级变慢会把整本页图留在内存，峰值曾达 20+ GB 并被看门狗终止。

## 5. 页级断点

每页结果写入 `<hash>.jsonl` 并 `flush`+`fsync`；整本成功才删台账、写 `.txt`、置 `done`。
异常重启后 `checkpoint.recover_stale()` 丢弃半本并重新入队。**不保留半成品。**

## 6. 引擎（`src/engine/v6fp16_engine.py`）

| 项 | 取值 | 依据 |
|---|---|---|
| det 精度 | FP32 | FP16 使精度降 0.47pp，速度慢 2.6% |
| rec 精度 | FP16 | 相对 FP32 +50%，逐字差异 0.008% |
| rec 输出 | argmax `(idx, val)` | 免去 187 MB logits 的 D2H，rec 阶段约 2× |
| rec 批 | 24，`padding=exact` | 批 32 无增益（2.02 ms/crop 平台） |
| cudnn | `HEURISTIC` | `EXHAUSTIVE` 对新批宽逐次搜索，单次 5–10 s |

## 7. 看守器（`runtime/ocr_supervisor.ps1`）

执行顺序固定（顺序错误会导致互相残杀）：

1. 命名互斥体保证单实例；记录自己启动的 pid。
2. 每 30 s 一轮：判活 → 内存看门狗 → 卡死判定 → 写健康快照。
3. 发现多个 pipe1 时，按 pid 复查命令行后终止多余实例。
4. 判定无 pipe1 后：先算 `pending`，再进入启动闸门。
5. 启动闸门默认要求"日志 60 s 未更新 + 连续两次空扫描"；若**无 pipe1 进程 + 有 pending + 日志静默 ≥20 s**，
   由 `runtime/ocr_line_liveness.ps1::ShouldBypassStartGate` 直接放行。

## 8. 失败处置

```
单页失败        → 引擎内重试
整本页数不足    → 重新入队并在本轮队尾重跑（上限 V6_SHORT_RETRY_MAX）
重跑仍不足      → 按实收落库，tags=salvaged_short_N
1 小时内被杀≥3次 → 隔离（priority=-5000）并告警
RSS 超限        → taskkill /T，交回看守器重启
```

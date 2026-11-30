#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage1_text.py - P1 文本直通流水线(纯 CPU, 多进程) + FTS5 索引
================================================================
处理 text 队列: 抽取正文 → 写 text/<hash>.txt → 更新置信度/公式密度 →
建 FTS5 索引。扫描件 PDF 自动重新分类到 ocr 队列(不重复处理)。
失败自动重试(升级策略), 超限标记 failed。
用法:
  python stage1_text.py              # 处理 text 队列直到空
  python stage1_text.py --limit 200  # 只处理 200 个(测试)
  python stage1_text.py --workers 8
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import config
import db
from common import get_logger, segment, shard_path

log = get_logger("stage1")


def _extract_worker(args):
    """进程池 worker: 抽取 + 写文本文件。返回 (hash, result_summary, wrote_path)。"""
    hash_, path = args
    from extract import extract
    result = extract(path)
    wrote = None
    if result["ok"] and result["has_text"] == 1 and result["chars"] >= config.MIN_TEXT_CHARS:
        txt_path = shard_path(config.TEXT_DIR, hash_, ".txt")
        try:
            with open(txt_path, "w", encoding="utf-8", errors="replace") as f:
                f.write(result["text"])
            wrote = txt_path
        except Exception as e:
            result["ok"] = False
            result["error"] = f"写文本失败: {e}"
    # 不把整本书文本塞回主进程, 只回传元数据
    result.pop("text", None)
    return hash_, result, wrote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=config.CPU_WORKERS)
    args = ap.parse_args()

    db.init_schema()
    log.info("=== P1 文本直通开始 ===")

    processed = 0
    done = 0
    scanned = 0
    failed = 0
    while True:
        batch = db.dequeue("text", limit=args.workers * 4)
        if not batch:
            break
        if args.limit and processed >= args.limit:
            break
        if args.limit:
            batch = batch[: args.limit - processed]

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_extract_worker, (b["hash"], b["path"])): b
                    for b in batch}
            for fut in as_completed(futs):
                b = futs[fut]
                processed += 1
                try:
                    h, result, wrote = fut.result()
                except Exception as e:
                    result = {"ok": False, "error": f"worker 崩溃: {e}",
                              "has_text": -1, "class": "unknown", "confidence": 0,
                              "formula_density": 0, "pages": 0, "image_count": 0,
                              "title": None, "author": None}
                    wrote = None

                qid = b["qid"]
                if result["ok"] and result["has_text"] == 0:
                    # 扫描件 → 移到 OCR 队列(古籍用专用路径)
                    ancient = config.is_ancient(
                        b.get("title") or b.get("filename"),
                        b.get("relpath") or "")
                    cls = "ancient" if ancient else "scanned"
                    db.mark_status(b["hash"], "pending", stage="",
                                   text_class=cls, has_text=0,
                                   pages=result.get("pages", 0),
                                   image_count=result.get("image_count", 0))
                    db.move_queue(qid, "ocr", priority=1 if ancient else 0)
                    scanned += 1
                    continue

                if result["ok"] and wrote:
                    db.mark_status(
                        b["hash"], "done", stage="text",
                        confidence=result.get("confidence", 0),
                        formula_density=result.get("formula_density", 0),
                        pages=result.get("pages", 0),
                        image_count=result.get("image_count", 0),
                        has_text=1,
                        text_class=result.get("class", "text"),
                        error=None)
                    # 标题/作者: 文件名兜底, PDF 元数据优先
                    title = result.get("title") or b.get("title") or b.get("filename")
                    author = result.get("author") or ""
                    if result.get("title") or result.get("author"):
                        db.mark_status(b["hash"], "done", stage="text",
                                       title=title, author=author)
                    # FTS: 用分词正文 + 原始正文(trigram)
                    try:
                        with open(wrote, encoding="utf-8", errors="replace") as f:
                            body = f.read()
                    except Exception:
                        body = ""
                    db.fts_insert(b["book_id"], title, author, body)

                    # 公式密集 → 移到 MinerU 公式增强队列(正文仍保留, 供检索)
                    fd = result.get("formula_density", 0)
                    if config.needs_formula(title, b.get("relpath") or "", fd):
                        db.move_queue(qid, "mineru", priority=0)
                        db.mark_status(b["hash"], "done", stage="text",
                                       tags="formula_pending")
                        done += 1
                        continue
                    db.done_task(qid)
                    done += 1
                else:
                    # 失败: 重试
                    if b["attempts"] + 1 < config.MAX_ATTEMPTS:
                        db.bump_attempt(qid)
                        db.requeue_with_backoff(qid, delay_s=10)
                        db.mark_status(b["hash"], "pending", stage="text",
                                       error=result.get("error"))
                    else:
                        db.mark_status(b["hash"], "failed", stage="text",
                                       error=result.get("error"))
                        db.done_task(qid)
                        failed += 1

        log.info(f"进度: 处理 {processed}, 完成 {done}, 扫描件 {scanned}, 失败 {failed}, "
                 f"队列剩余 {db.queue_remaining('text')}")

    log.info("=== P1 完成 ===")
    log.info(f"总计: 处理 {processed}, 完成 {done}, 扫描件 {scanned}, 失败 {failed}")


if __name__ == "__main__":
    main()

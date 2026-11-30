#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""demote_book.py — 对"反复卡死"的书执行降级：丢队尾 / 直接判失败。

背景(2026-10-01): OCR 生产里存在一批**确定性卡死**的大书, 每轮都跑到 99.6% 后
在 det_post/rec 段死锁, 被看门狗 taskkill → 重排 → 再跑, 单本可空转十几小时
(实测 book 12067 在节点被重跑 5 轮 / 19.7h; 本机 book 43307 一天被杀 3 次)。

原来只有"内存回收"路径会隔离(priority=-5000), **卡死路径完全没有隔离**, 所以这类书
会无限循环。本工具提供分级处置:

  --mode tail    丢到队尾(priority 设为一个很低的负值), 让别的书先做  ← 默认
  --mode fail    直接判失败(status=failed, 从队列摘除), 不再重试
  --mode list    只列出"疑似反复卡死"的书(读 meta_kv 的 ckpt_recover 计数), 不改动

用法:
  python demote_book.py --book 43307 --mode tail
  python demote_book.py --book 43307 --mode fail
  python demote_book.py --mode list
  python demote_book.py --auto --threshold 5          # 把计数>=5 的全部丢队尾
  python demote_book.py --auto --threshold 8 --mode fail
"""
import argparse
import io
import json
import os
import sqlite3
import sys
import time
# ---- 路径解析（去隐私化后的包内布局；均可用环境变量覆盖）----
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.environ.get("KB_TOOLS_DIR", os.path.join(_PKG_ROOT, "tools"))
SRCDIR = os.environ.get("KB_SRC_DIR", os.path.join(_PKG_ROOT, "src"))
RUNTIME = os.environ.get("KB_RUNTIME_DIR", os.path.join(_PKG_ROOT, "runtime"))
PKG = _PKG_ROOT
VENV = os.environ.get("KB_VENV", os.path.join(_PKG_ROOT, ".venv"))
VENV_MINERU = os.environ.get("KB_MINERU_VENV", "")
PLATFORM_TOOLS = os.environ.get("KB_PLATFORM_TOOLS", "")
LEGACY = ""
LOGDIR = os.environ.get("KB_LOGDIR", "")
WORKDIR = os.environ.get("KB_WORKDIR", "")
KBDATA = os.environ.get("KB_DST", os.path.join(_PKG_ROOT, "data"))
BOOKSRC = os.environ.get("KB_SRC", os.path.join(_PKG_ROOT, "inbox"))
PADDLEX = os.environ.get("KB_MODELS", os.path.join(_PKG_ROOT, "models"))
USERHOME = os.environ.get("USERPROFILE", "")
FONT = os.environ.get("KB_FONT", "")
NODE_ROOT = os.environ.get("KB_NODE_ROOT", "")
LAN_IP = ""

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + r"\kb_v2")
try:
    import config
    DB = config.DB_PATH
except Exception:
    DB = os.environ.get("KB_DB", os.path.join(_PKG, "data", "kb.db"))

BAK = os.environ.get("KB_QUARANTINE_BAK", os.path.join(_PKG, "data", "_work", "quarantine_bak"))
TAIL_PRIORITY = -1000      # 队尾(比常规 0 低; 隔离用 -5000 更低)


def _conn():
    return sqlite3.connect(DB, timeout=60)


def recovery_count(c, bid):
    """读页级断点/看门狗记录的"被中断次数"。"""
    try:
        r = c.execute("SELECT v FROM meta_kv WHERE k=?", ("ckpt_recover:%d" % bid,)).fetchone()
        return int(json.loads(r[0])) if r and r[0] is not None else 0
    except Exception:
        return 0


def list_suspects(c, threshold=3):
    try:
        rows = c.execute("SELECT k, v FROM meta_kv WHERE k LIKE 'ckpt_recover:%'").fetchall()
    except Exception:
        return []
    out = []
    for k, v in rows:
        try:
            n = int(json.loads(v))
        except Exception:
            continue
        if n < threshold:
            continue
        try:
            bid = int(k.split(":")[1])
        except Exception:
            continue
        b = c.execute("SELECT status, pages, substr(coalesce(title,filename),1,40) "
                      "FROM books WHERE id=?", (bid,)).fetchone()
        q = c.execute("SELECT priority, attempts FROM queue WHERE book_id=? AND stage='ocr'",
                      (bid,)).fetchone()
        if b:
            out.append({"book_id": bid, "count": n, "status": b[0], "pages": b[1],
                        "title": b[2], "queue": q})
    return sorted(out, key=lambda x: -x["count"])


def demote(c, bid, mode, reason):
    row = c.execute("SELECT q.id, q.priority, q.attempts, b.status, b.hash, b.pages "
                    "FROM queue q JOIN books b ON b.id=q.book_id "
                    "WHERE q.book_id=? AND q.stage='ocr'", (bid,)).fetchone()
    snap = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "book_id": bid,
            "mode": mode, "reason": reason, "before": row}
    os.makedirs(BAK, exist_ok=True)
    p = os.path.join(BAK, "demote_%d_%s.json" % (bid, time.strftime("%Y%m%d-%H%M%S")))
    io.open(p, "w", encoding="utf-8").write(json.dumps(snap, ensure_ascii=False, indent=1))

    if mode == "fail":
        if row:
            c.execute("UPDATE books SET status='failed', stage='ocr', error=? WHERE id=?",
                      ("反复卡死已判失败(%s)" % reason, bid))
            c.execute("DELETE FROM queue WHERE book_id=? AND stage='ocr'", (bid,))
        else:
            c.execute("UPDATE books SET status='failed', stage='ocr', error=? WHERE id=?",
                      ("反复卡死已判失败(%s)" % reason, bid))
        return "failed(已摘除队列)  reason=%s" % reason

    # mode == tail
    if row:
        c.execute("UPDATE queue SET priority=?, next_at=? WHERE book_id=? AND stage='ocr'",
                  (TAIL_PRIORITY, time.time() + 30.0, bid))
        c.execute("UPDATE books SET status='pending', stage='ocr', error=? WHERE id=?",
                  ("反复卡死已丢队尾(%s)" % reason, bid))
        return "tail(priority=%d)  reason=%s" % (TAIL_PRIORITY, reason)
    return "no-queue-row(未在 ocr 队列, 仅记录)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", type=int)
    ap.add_argument("--mode", choices=["tail", "fail", "list"], default="tail")
    ap.add_argument("--reason", default="反复卡死")
    ap.add_argument("--auto", action="store_true", help="对所有计数>=threshold 的书批量处置")
    ap.add_argument("--threshold", type=int, default=5)
    a = ap.parse_args()

    c = _conn()
    try:
        if a.mode == "list" or (a.auto and a.mode == "list"):
            sus = list_suspects(c, a.threshold)
            if not sus:
                print("无计数>=%d 的书" % a.threshold)
                return 0
            print("=== 疑似反复卡死的书 (threshold=%d) ===" % a.threshold)
            for s in sus:
                print("  book %-6s 中断 %-3d 次  status=%-8s pages=%-6s queue=%s  %s"
                      % (s["book_id"], s["count"], s["status"], s["pages"], s["queue"], s["title"]))
            return 0

        targets = []
        if a.auto:
            targets = [s["book_id"] for s in list_suspects(c, a.threshold)]
            if not targets:
                print("无计数>=%d 的书, 无需处置" % a.threshold)
                return 0
        elif a.book:
            targets = [a.book]
        else:
            print("需要 --book 或 --auto")
            return 2

        c.execute("BEGIN IMMEDIATE")
        for bid in targets:
            n = recovery_count(c, bid)
            res = demote(c, bid, a.mode, "%s(中断%d次)" % (a.reason, n))
            print("  book %-6s 中断%-3d次 -> %s" % (bid, n, res))
        c.commit()
        print("完成: %d 本按 mode=%s 处置" % (len(targets), a.mode))
        return 0
    finally:
        c.close()


if __name__ == "__main__":
    sys.exit(main())

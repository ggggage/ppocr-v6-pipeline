#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""queue_pending.py - 打印队列里**真正可处理**（books.status='pending'）的本数。

为什么单独成文件：监督器要据此判定"还有没有活"来自动停机。
  * 判据必须是**队列/产物**，不能是进程 —— 进程是保活手段自己造出来的，用进程判定会永远为真。
  * 必须带 `books.status='pending'` 这个 JOIN 条件：队列里可能残留大量指向 done/failed 的
    **死行**（历史遗留），只看 queue 行数会把"没活"误判成"有活"，导致监督器空转
    （2026-10-15 实测：ocr 队列 22 行，其中 pending 只有 0 本）。

用法：
  python queue_pending.py          # 打印全部阶段：ocr=5 text=2
  python queue_pending.py ocr      # 只打印某阶段的本数（单个整数，便于脚本取值）
"""
import os
import sqlite3
import sys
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

KB = os.environ.get("KB_DB", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "kb.db"))
stage = sys.argv[1] if len(sys.argv) > 1 else ""

try:
    c = sqlite3.connect("file:%s?mode=ro" % KB.replace("\\", "/"), uri=True, timeout=30)
    if stage:
        n = c.execute(
            "SELECT COUNT(*) FROM queue q JOIN books b ON b.id=q.book_id "
            "WHERE q.stage=? AND b.status='pending'", (stage,)).fetchone()[0]
        print(n)
    else:
        rows = c.execute(
            "SELECT q.stage, COUNT(*) FROM queue q JOIN books b ON b.id=q.book_id "
            "WHERE b.status='pending' GROUP BY 1").fetchall()
        if not rows:
            print("none=0")
        for s, n in rows:
            print("%s=%d" % (s, n))
    c.close()
except Exception as e:
    # 读不了库时打印 -1：调用方应把它当作"不确定"，**不要**据此停机
    print(-1)
    sys.stderr.write("queue_pending: %s\n" % e)

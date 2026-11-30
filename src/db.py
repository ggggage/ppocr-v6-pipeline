#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
db.py - SQLite 层: 元数据表 + FTS5 全文索引 + 任务队列 + (可选)向量表
=========================================================================
单文件 kb.db。所有写操作幂等(INSERT ... ON CONFLICT DO UPDATE)。
FTS5 用 trigram tokenizer(3+ 字 CJK / 任意 Latin 子串) + 分词列(unicode61)。
"""
import json
import os
import sqlite3
import threading

import config

# 进程内每线程一个连接(WAL 模式支持多读者)
_local = threading.local()


def connect():
    conn = getattr(_local, "conn", None)
    if conn is None:
        os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
        conn = sqlite3.connect(config.DB_PATH, timeout=60)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=60000")
        conn.execute("PRAGMA cache_size=-65536")
        _local.conn = conn
    return conn


def init_schema():
    c = connect()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS books (
        id          INTEGER PRIMARY KEY,
        hash        TEXT UNIQUE,          -- blake2b-128 内容哈希
        path        TEXT,                 -- 源绝对路径
        relpath     TEXT,
        filename    TEXT,
        title       TEXT,
        author      TEXT,
        ext         TEXT,                 -- 规范扩展名
        size        INTEGER,
        mtime_ns    INTEGER,
        pages       INTEGER,
        has_text    INTEGER DEFAULT -1,   -- 1 有文字层 / 0 扫描 / -1 未知
        text_class  TEXT,                 -- text|scanned|mixed|image|audio|skip
        category    TEXT,
        confidence  REAL DEFAULT 0,       -- 抽取置信度 0-1
        formula_density REAL DEFAULT 0,   -- 公式密度 0-1
        image_count INTEGER DEFAULT 0,
        status      TEXT DEFAULT 'pending', -- pending|queued|done|failed|skipped|excluded
        stage       TEXT DEFAULT '',      -- 当前/完成阶段
        summary     TEXT,
        tags        TEXT,
        error       TEXT,
        scanned_at  TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_books_ext ON books(ext);
    CREATE INDEX IF NOT EXISTS idx_books_status ON books(status);
    CREATE INDEX IF NOT EXISTS idx_books_mtime ON books(size, mtime_ns);
    CREATE INDEX IF NOT EXISTS idx_books_class ON books(text_class);

    -- FTS5 双表:
    --   fts  (trigram)  : 原始文本, 3+ 字 CJK / 任意 Latin 子串
    --   fts2 (unicode61): 二元组化文本, 覆盖 2 字中文词
    CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
        title, author, body, tokenize='trigram'
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS fts2 USING fts5(
        title, author, body, tokenize='unicode61'
    );

    -- 任务队列(断点续跑)
    CREATE TABLE IF NOT EXISTS queue (
        id          INTEGER PRIMARY KEY,
        book_id     INTEGER UNIQUE,
        stage       TEXT,
        priority    INTEGER DEFAULT 0,   -- 数值越大越优先(小文件优先)
        attempts    INTEGER DEFAULT 0,
        next_at     REAL,                -- 下次可运行时间戳(退避)
        FOREIGN KEY(book_id) REFERENCES books(id)
    );

    -- 元信息
    CREATE TABLE IF NOT EXISTS meta_kv (k TEXT PRIMARY KEY, v TEXT);
    """)
    c.commit()


def upsert_book(rec):
    """插入/更新一本书元数据。rec 至少含 hash。返回 book id。"""
    c = connect()
    cols = list(rec.keys())
    placeholders = ",".join("?" for _ in cols)
    updates = ",".join(f"{k}=excluded.{k}" for k in cols if k != "hash")
    sql = (f"INSERT INTO books ({','.join(cols)}) VALUES ({placeholders}) "
           f"ON CONFLICT(hash) DO UPDATE SET {updates}")
    c.execute(sql, [rec[k] for k in cols])
    c.commit()
    return get_id_by_hash(rec["hash"])


def get_id_by_hash(h):
    c = connect()
    r = c.execute("SELECT id FROM books WHERE hash=?", (h,)).fetchone()
    return r[0] if r else None


def get_book_by_hash(h):
    c = connect()
    c.row_factory = sqlite3.Row
    r = c.execute("SELECT * FROM books WHERE hash=?", (h,)).fetchone()
    c.row_factory = None
    return dict(r) if r else None


def mark_status(hash_, status, stage="", error=None, **extra):
    c = connect()
    sets = ["status=?", "stage=?"]
    args = [status, stage]
    if error is not None:
        sets.append("error=?")
        args.append(error[:2000])
    for k, v in extra.items():
        sets.append(f"{k}=?")
        args.append(v)
    args.append(hash_)
    c.execute(f"UPDATE books SET {','.join(sets)} WHERE hash=?", args)
    c.commit()


def enqueue(book_id, stage, priority=0):
    c = connect()
    c.execute("""INSERT INTO queue(book_id, stage, priority, attempts, next_at)
                 VALUES(?,?,?,0,0)
                 ON CONFLICT(book_id) DO UPDATE SET stage=excluded.stage""",
              (book_id, stage, priority))
    c.commit()


def dequeue(stage, limit=1):
    """取一批待处理任务(按 priority desc, next_at<=now)。"""
    import time
    c = connect()
    c.row_factory = sqlite3.Row
    rows = c.execute("""
        SELECT q.id AS qid, q.book_id, q.attempts, b.hash, b.path, b.ext,
               b.size, b.pages, b.has_text, b.text_class, b.title, b.filename,
               b.relpath
        FROM queue q JOIN books b ON b.id = q.book_id
        WHERE q.stage=? AND q.next_at <= ? AND b.status='pending'
        ORDER BY q.priority DESC, b.size ASC
        LIMIT ?
    """, (stage, time.time(), limit)).fetchall()
    c.row_factory = None
    return [dict(r) for r in rows]


def bump_attempt(qid):
    c = connect()
    c.execute("UPDATE queue SET attempts=attempts+1 WHERE id=?", (qid,))
    c.commit()


def done_task(qid):
    c = connect()
    c.execute("DELETE FROM queue WHERE id=?", (qid,))
    c.commit()


def move_queue(qid, new_stage, priority=0):
    """把已有队列行直接改到新阶段(原子, 避免 enqueue+done 的删行漏洞)。"""
    c = connect()
    c.execute("UPDATE queue SET stage=?, priority=?, attempts=0, next_at=0 "
              "WHERE id=?", (new_stage, priority, qid))
    c.commit()


def requeue_with_backoff(qid, delay_s=30):
    import time
    c = connect()
    c.execute("UPDATE queue SET next_at=? WHERE id=?", (time.time() + delay_s, qid))
    c.commit()


def queue_remaining(stage):
    c = connect()
    return c.execute("SELECT COUNT(*) FROM queue WHERE stage=?", (stage,)).fetchone()[0]


# ---------------- FTS ----------------
def fts_insert(book_id, title, author, body):
    """写入双索引: 原始(trigram) + 二元组化(unicode61)。
    body 会被截断到 config.FTS_BODY_SAMPLE。"""
    from common import segment
    title = title or ""
    author = author or ""
    body = (body or "")[: config.FTS_BODY_SAMPLE]
    seg_title = segment(title)
    seg_author = segment(author)
    seg_body = segment(body)
    c = connect()
    c.execute("DELETE FROM fts WHERE rowid=?", (book_id,))
    c.execute("DELETE FROM fts2 WHERE rowid=?", (book_id,))
    c.execute("INSERT INTO fts(rowid, title, author, body) VALUES(?,?,?,?)",
              (book_id, title, author, body))
    c.execute("INSERT INTO fts2(rowid, title, author, body) VALUES(?,?,?,?)",
              (book_id, seg_title, seg_author, seg_body))
    c.commit()


def _safe_query(q):
    return q.replace('"', '""').strip()


def fts_search(query, limit=50):
    """双表检索并合并去重。
    对 fts(trigram) 用短语查询; 对 fts2(unicode61) 用二元组化后的短语。
    返回 [{id,title,author,snippet,rank}]。"""
    from common import segment_query
    c = connect()
    c.row_factory = sqlite3.Row
    safe = _safe_query(query)
    merged = {}  # id -> dict

    # 表1: trigram
    try:
        rows = c.execute("""
            SELECT rowid AS id, title, author,
                   snippet(fts, 2, '<b>', '</b>', '…', 40) AS snippet,
                   bm25(fts, 10.0, 5.0, 1.0) AS rank
            FROM fts WHERE fts MATCH ? ORDER BY rank LIMIT ?
        """, (f'"{safe}"', limit)).fetchall()
        for r in rows:
            merged[r["id"]] = {"id": r["id"], "title": r["title"],
                               "author": r["author"], "snippet": r["snippet"],
                               "rank": r["rank"]}
    except Exception:
        pass

    # 表2: unicode61(二元组)
    try:
        seg_q = segment_query(query)
        if seg_q:
            rows2 = c.execute("""
                SELECT rowid AS id, title, author,
                       snippet(fts2, 2, '<b>', '</b>', '…', 40) AS snippet,
                       bm25(fts2, 10.0, 5.0, 1.0) AS rank
                FROM fts2 WHERE fts2 MATCH ? ORDER BY rank LIMIT ?
            """, (f'"{seg_q}"', limit)).fetchall()
            for r in rows2:
                if r["id"] in merged:
                    merged[r["id"]]["rank"] = min(merged[r["id"]]["rank"], r["rank"])
                else:
                    merged[r["id"]] = {"id": r["id"], "title": r["title"],
                                       "author": r["author"], "snippet": r["snippet"],
                                       "rank": r["rank"]}
    except Exception:
        pass

    c.row_factory = None
    results = sorted(merged.values(), key=lambda x: x["rank"])
    # 用真实标题/作者回填(fts2 存的是二元组, 展示用原始值)
    for r in results:
        rr = c.execute("SELECT title, author, confidence FROM books WHERE id=?",
                       (r["id"],)).fetchone()
        if rr:
            r["title"] = rr[0] or r["title"]
            r["author"] = rr[1] or r["author"]
            r["confidence"] = rr[2]
    return results[:limit]


# ---------------- 向量表(sqlite-vec, 可选) ----------------
def ensure_vec_table(dim):
    """尝试创建 sqlite-vec 向量表; 不可用则返回 False(不影响主流程)。"""
    try:
        import sqlite_vec
        c = connect()
        c.enable_load_extension(True)
        # Windows 下按包内绝对路径加载(按名加载会找不到模块)
        _vec_dll = os.path.join(os.path.dirname(sqlite_vec.__file__), "vec0.dll")
        if os.path.exists(_vec_dll):
            c.load_extension(_vec_dll)
        else:
            c.load_extension("vec0")
        c.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec USING vec0(
                embedding float[{dim}]
            )
        """)
        c.commit()
        return True
    except Exception:
        return False


def vec_insert(rowid, vec):
    c = connect()
    c.execute("INSERT INTO vec(rowid, embedding) VALUES(?, ?)",
              (rowid, json.dumps(vec)))
    c.commit()


def vec_search(vec, k=10):
    c = connect()
    c.row_factory = sqlite3.Row
    rows = c.execute("""
        SELECT rowid, distance FROM vec
        WHERE embedding MATCH ?
        ORDER BY distance LIMIT ?
    """, (json.dumps(vec), k)).fetchall()
    c.row_factory = None
    return [(r["rowid"], r["distance"]) for r in rows]


# ---------------- meta_kv ----------------
def set_meta(k, v):
    c = connect()
    c.execute("INSERT INTO meta_kv(k,v) VALUES(?,?) "
              "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))
    c.commit()


def get_meta(k, default=None):
    c = connect()
    r = c.execute("SELECT v FROM meta_kv WHERE k=?", (k,)).fetchone()
    return json.loads(r[0]) if r else default

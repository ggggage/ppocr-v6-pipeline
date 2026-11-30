#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common.py - 公共工具: 日志 / 哈希 / 格式嗅探 / 中文分词 / 进程隔离 / 编码修复
"""
import hashlib
import logging
import os
import re
import subprocess
import sys
from datetime import datetime

import config

# 从 config 再导出(供其它模块统一从 common 引用)
from config import formula_density, valid_char_ratio  # noqa: F401

# ---------------- 日志 ----------------
_LOGGER = None


def get_logger(name="kb"):
    global _LOGGER
    if _LOGGER is not None:
        return _LOGGER
    os.makedirs(config.LOG_DIR, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(os.path.join(config.LOG_DIR, "kb.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    _LOGGER = logger
    return logger


log = get_logger()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------- 哈希 / 去重 ----------------
def content_hash(path, quick_key=None):
    """BLAKE2b-128 内容哈希(比 SHA1 快, 128bit 碰撞可忽略)。
    若 quick_key=(size,mtime_ns) 与已记录一致且提供 cached_hash, 可跳过重读。
    此函数仅做内容哈希; 去重短路在 db 层用 (size,mtime) 索引实现。"""
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def size_mtime_key(path):
    st = os.stat(path)
    return (st.st_size, st.st_mtime_ns)


# ---------------- 路径 / 清理 ----------------
ILLEGAL = re.compile(r'[\\/:*?"<>|\r\n]')


def sanitize(name):
    name = ILLEGAL.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(".")
    return name or "未命名"


def shard_path(base_dir, digest, ext=""):
    """text/ocr/meta 等按 hash 前2位分片: base/ab/abcdef....txt"""
    sub = os.path.join(base_dir, digest[:2])
    os.makedirs(sub, exist_ok=True)
    return os.path.join(sub, digest + ext)


# ---------------- 格式嗅探 ----------------
PDF_MAGIC = b"%PDF"
ZIP_MAGIC = b"PK\x03\x04"


def sniff_format(path):
    """扩展名 + 魔数双重判定, 返回规范扩展名(小写, 含点)或 None。
    修复伪装文件: .pdf 实际是 HTML/XML/EPUB 等。"""
    ext = os.path.splitext(path)[1].lower()
    try:
        with open(path, "rb") as f:
            head = f.read(16)
    except Exception:
        return ext or None
    if head.startswith(PDF_MAGIC):
        return ".pdf"
    if head.startswith(ZIP_MAGIC):
        # zip 族: 保留扩展名(epub/docx 内部有 mimetype 区分)
        return ext if ext in (".epub", ".docx", ".zip", ".cbz") else ".zip"
    if ext == ".pdf":
        # 伪装成 pdf 的文本/标记文件
        low = head.lstrip().lower()
        if low.startswith((b"<html", b"<!doc", b"<?xml", b"<htm")):
            return ".html"
        if low.startswith(b"mobi"):
            return ".mobi"
    return ext or None


def is_excluded(ext):
    return ext in config.EXCLUDED_FORMATS


def is_unhandled(ext):
    return ext in config.UNHANDLED_FORMATS


# ---------------- 中文分词 / 二元组索引(FTS5 用) ----------------
# 采用字符二元组(overlapping bigram)处理 CJK: 覆盖任意 2 字子串查询,
# 零依赖、无词典。拉丁/数字按词。用于 FTS5 unicode61 索引。

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_LATIN_RE = re.compile(r"[A-Za-z0-9_]+")


def segment(text):
    """把文本转成空格分隔 token(CJK→重叠二元组+末单字, 拉丁→词小写)。
    返回用于 FTS5 unicode61 索引的字符串。"""
    tokens = []

    def emit_latin(m):
        tokens.append(m.group(0).lower())

    def emit_cjk(m):
        run = m.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i:i + 2])
            tokens.append(run[-1])

    pos = 0
    for m in _CJK_RE.finditer(text):
        pre = text[pos:m.start()]
        for lm in _LATIN_RE.finditer(pre):
            emit_latin(lm)
        emit_cjk(m)
        pos = m.end()
    tail = text[pos:]
    for lm in _LATIN_RE.finditer(tail):
        emit_latin(lm)
    return " ".join(t for t in tokens if t)


def segment_query(q):
    """检索时把查询转成 token 串(只保留 CJK 重叠二元组, 不带末尾单字,
    避免短语匹配错位; 拉丁保留整词)。"""
    tokens = []
    for m in _CJK_RE.finditer(q):
        run = m.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i:i + 2])
    for lm in _LATIN_RE.finditer(q):
        tokens.append(lm.group(0).lower())
    return " ".join(tokens)


# ---------------- 编码修复(TXT 等) ----------------
def decode_text_bytes(raw: bytes):
    """charset-normalizer 探测 + ftfy 修复乱码, 返回 UTF-8 str。"""
    from charset_normalizer import from_bytes
    best = from_bytes(raw).best()
    if best is None:
        # 兜底: 依次尝试常见编码
        for enc in ("utf-8", "gb18030", "big5", "utf-16", "latin-1"):
            try:
                return raw.decode(enc, errors="replace")
            except Exception:
                continue
        return raw.decode("utf-8", errors="replace")
    text = str(best)
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except Exception:
        pass
    return text


# ---------------- 进程隔离(坏文件只炸单任务) ----------------
def run_isolated(cmd, timeout=120, cwd=None):
    """subprocess.run 并确保超时杀进程树(Windows: taskkill /T)。"""
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout,
                              cwd=cwd, creationflags=subprocess.CREATE_NO_WINDOW
                              if os.name == "nt" else 0)
    except subprocess.TimeoutExpired as e:
        _kill_tree(e.cmd[0] if isinstance(e.cmd, (list, tuple)) else cmd[0])
        raise


def _kill_tree(exe_name):
    try:
        subprocess.run(["taskkill", "/F", "/T", "/IM", os.path.basename(exe_name)],
                       capture_output=True, timeout=15,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception:
        pass


# ---------------- 页码锚点 ----------------
def page_marker(page_idx):
    """在抽取文本中插入分页标记, 供检索时定位页码。"""
    return f"\n\u000c[第 {page_idx} 页]\n"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract.py - 纯 CPU 文本抽取(第 1 层直通)
============================================
每种格式一个 handler, 统一返回:
  {ok, text, chars, confidence, formula_density, has_text, pages, image_count, error}

置信度计算:
  - PDF: 文本层覆盖率(有字页/抽样页) × 有效字符率
  - 其它: 有效字符率
公式密度 / 图片数量 一并估算, 供后续 MinerU/OCR 增强路由。
"""
import os
import re

import config
from common import (decode_text_bytes, formula_density, page_marker,
                    sniff_format, valid_char_ratio)


# ============================================================
#  PDF (pypdfium2: 快 + 保留字符, 无需 pdfminer)
# ============================================================
def _extract_pdf(path):
    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(path)
    except Exception as e:
        return _fail(f"PDF 打开失败: {e}")
    meta = {}
    try:
        meta = pdf.get_metadata() or {}
    except Exception:
        pass
    title = (meta.get("Title") or "").strip() or None
    author = (meta.get("Author") or "").strip() or None
    try:
        n = len(pdf)
        if n == 0:
            return _fail("PDF 0 页")
        sample = min(n, config.SCAN_SAMPLE_PAGES)
        step = max(1, n // sample)
        sample_idx = list(range(0, n, step))[:sample]

        page_texts = []
        page_char_counts = []
        for i in sample_idx:
            page = pdf[i]
            tp = page.get_textpage()
            t = tp.get_text_range() or ""
            page_texts.append(t)
            page_char_counts.append(len(t.strip()))
            tp.close()
            page.close()

        avg_chars = sum(page_char_counts) / len(page_char_counts)
        pages_with_text = sum(1 for c in page_char_counts if c >= 20)
        coverage = pages_with_text / len(page_char_counts)

        # 判定文字层
        if avg_chars >= config.TEXT_LAYER_PAGE_THRESHOLD:
            has_text = 1
        else:
            has_text = 0

        # 扫描件: 不抽全文(交给 OCR), 直接返回分类
        if not has_text:
            pdf.close()
            return {
                "ok": True, "text": "", "chars": 0, "confidence": 0.0,
                "formula_density": 0.0, "has_text": 0, "pages": n,
                "image_count": n,  # 整本视为图片页
                "error": None, "class": "scanned",
                "title": title, "author": author,
            }

        # 有文字层 → 抽全文(逐页, 带页码锚点)
        parts = []
        total_chars = 0
        low_text_pages = 0
        for i in range(n):
            page = pdf[i]
            tp = page.get_textpage()
            t = (tp.get_text_range() or "").strip()
            total_chars += len(t)
            if len(t) < 20:
                low_text_pages += 1
            if t:
                parts.append(page_marker(i + 1) + t)
            tp.close()
            page.close()
        pdf.close()

        full = "\n".join(parts)
        vr = valid_char_ratio(full)
        conf = round(min(0.5 * coverage + 0.5 * vr, 1.0), 4)
        fd = formula_density(full)
        text_class = "text" if low_text_pages <= n * 0.3 else "mixed"
        return {
            "ok": True, "text": full, "chars": total_chars,
            "confidence": conf, "formula_density": fd,
            "has_text": 1, "pages": n,
            "image_count": low_text_pages,
            "error": None, "class": text_class,
            "title": title, "author": author,
        }
    except Exception as e:
        try:
            pdf.close()
        except Exception:
            pass
        return _fail(f"PDF 抽取异常: {e}")


# ============================================================
#  TXT (编码探测 + ftfy)
# ============================================================
def _extract_txt(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        text = decode_text_bytes(raw)
        text = text.replace("\x00", "")  # 去 NUL
        if len(text.strip()) < config.MIN_TEXT_CHARS:
            return _fail("TXT 内容过短", text=text)
        return _ok(text)
    except Exception as e:
        return _fail(f"TXT 读取失败: {e}")


# ============================================================
#  pandoc 系(EPUB / RTF → plain)
# ============================================================
def _extract_epub_zip(path):
    """EPUB 回退: pandoc 失败时直接解 zip → html → bs4(容错损坏 epub)。"""
    import zipfile
    from bs4 import BeautifulSoup
    parts = []
    try:
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist()
                     if n.lower().endswith((".html", ".xhtml", ".htm"))]
            for n in names:
                try:
                    raw = z.read(n)
                    text = decode_text_bytes(raw)
                    soup = BeautifulSoup(text, "html.parser")
                    for tag in soup(["script", "style"]):
                        tag.decompose()
                    b = soup.get_text("\n")
                    if b.strip():
                        parts.append(b)
                except Exception:
                    continue
    except Exception as e:
        return _fail(f"EPUB 解包失败: {e}")
    text = "\n".join(parts)
    if len(text.strip()) < config.MIN_TEXT_CHARS:
        return _fail("EPUB 内容过短", text=text)
    return _ok(text)


def _extract_epub(path):
    import pypandoc
    try:
        text = pypandoc.convert_file(path, "plain", format="epub",
                                     extra_args=["--wrap=none"])
        if text and len(text.strip()) >= config.MIN_TEXT_CHARS:
            return _ok(text)
    except Exception:
        pass
    return _extract_epub_zip(path)


def _extract_pandoc(path, fmt):
    import pypandoc
    try:
        text = pypandoc.convert_file(path, "plain", format=fmt,
                                     extra_args=["--wrap=none"])
        if not text or len(text.strip()) < config.MIN_TEXT_CHARS:
            return _fail(f"{fmt} 内容过短", text=text or "")
        return _ok(text)
    except Exception as e:
        return _fail(f"{fmt} pandoc 失败: {e}")


# ============================================================
#  DOCX (python-docx, 保段落)
# ============================================================
def _extract_docx(path):
    import docx
    try:
        d = docx.Document(path)
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        # 表格内容也抽
        for tbl in d.tables:
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n".join(parts)
        if len(text.strip()) < config.MIN_TEXT_CHARS:
            return _fail("DOCX 内容过短", text=text)
        return _ok(text)
    except Exception as e:
        return _fail(f"DOCX 失败: {e}")


# ============================================================
#  MOBI / AZW3 / AZW (mobi lib → html → bs4)
# ============================================================
def _extract_mobi(path):
    import mobi
    from bs4 import BeautifulSoup
    try:
        tempdir, filepath = mobi.extract(path)
        # filepath 通常是解包出的 html
        html_files = []
        if filepath and os.path.isfile(filepath):
            html_files.append(filepath)
        else:
            for root, _, files in os.walk(tempdir):
                for f in files:
                    if f.lower().endswith((".html", ".htm", ".xhtml")):
                        html_files.append(os.path.join(root, f))
        parts = []
        for hf in html_files:
            try:
                with open(hf, "rb") as f:
                    raw = f.read()
                text = decode_text_bytes(raw)
                soup = BeautifulSoup(text, "html.parser")
                for tag in soup(["script", "style"]):
                    tag.decompose()
                body = soup.get_text("\n")
                if body.strip():
                    parts.append(body)
            except Exception:
                continue
        text = "\n".join(parts)
        if len(text.strip()) < config.MIN_TEXT_CHARS:
            return _fail("MOBI 内容过短", text=text)
        return _ok(text)
    except Exception as e:
        return _fail(f"MOBI 失败: {e}")


# ============================================================
#  HTML / HTM (bs4)
# ============================================================
def _extract_html(path):
    from bs4 import BeautifulSoup
    try:
        with open(path, "rb") as f:
            raw = f.read()
        text = decode_text_bytes(raw)
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        body = soup.get_text("\n")
        # 压缩连续空行
        body = re.sub(r"\n\s*\n+", "\n", body).strip()
        if len(body) < config.MIN_TEXT_CHARS:
            return _fail("HTML 内容过短", text=body)
        return _ok(body)
    except Exception as e:
        return _fail(f"HTML 失败: {e}")


# ============================================================
#  统一入口
# ============================================================
def _ok(text):
    text = text.replace("\x00", "")
    vr = valid_char_ratio(text)
    return {
        "ok": True, "text": text, "chars": len(text.strip()),
        "confidence": round(vr, 4),
        "formula_density": formula_density(text),
        "has_text": 1, "pages": 0, "image_count": 0,
        "error": None, "class": "text",
        "title": None, "author": None,
    }


def _fail(msg, text=""):
    return {
        "ok": False, "text": text, "chars": 0, "confidence": 0.0,
        "formula_density": 0.0, "has_text": -1, "pages": 0, "image_count": 0,
        "error": msg, "class": "unknown",
        "title": None, "author": None,
    }


def extract(path):
    """按格式路由抽取。返回 result dict。"""
    ext = sniff_format(path) or os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _extract_pdf(path)
    if ext == ".txt":
        return _extract_txt(path)
    if ext == ".epub":
        return _extract_epub(path)
    if ext == ".rtf":
        return _extract_pandoc(path, "rtf")
    if ext == ".docx":
        return _extract_docx(path)
    if ext in (".mobi", ".azw3", ".azw"):
        return _extract_mobi(path)
    if ext in (".html", ".htm"):
        return _extract_html(path)
    return _fail(f"不支持的文本格式: {ext}")

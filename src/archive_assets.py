# -*- coding: utf-8 -*-
"""资产归档 A/B（写盘侧，不改任何 OCR 数值）

A 少字页原图: 页文本 < MIN_CHARS 且非空白页 → images/pages/<hh>/<hash>/p<NNNN>.jpg
B 页内插图   : B1 页内 PdfImage 对象（面积占比 ∈ [MIN_AREA, SKIP_FULL)、尺寸达标、去重）
               B2 由 det 文字框推出的"非文字大块"（块状、面积达标、内容非空白）
               → images/figs/<hh>/<hash>/p<NNNN>_<k>.jpg

要点：先静态判定（不渲染），只对"命中页"渲染一次；扫描整页(≥SKIP_FULL)归 A 管，不算插图。
返回 {"pages": {page: rel}, "figs": {page: [rel,...]}}；rel 相对 <KB_DST>。
"""
import os
import hashlib
import numpy as np
from PIL import Image
import pypdfium2 as pdfium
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

ROOT = os.environ.get("KB_DST", KBDATA)
IMG_ROOT = os.path.join(ROOT, "images")


def _f(k, d):
    try:
        return float(os.environ.get(k, d))
    except Exception:
        return float(d)


def _i(k, d):
    try:
        return int(float(os.environ.get(k, d)))
    except Exception:
        return int(d)


def enabled():
    return os.environ.get("V6_ASSETS", "1") != "0"


def _rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def _max_empty_rect(covered):
    """最大全 False 矩形（柱状图法）。covered: bool[H,W] → (r0,c0,r1,c1), area"""
    h, w = covered.shape
    heights = [0] * w
    best, best_a = (0, 0, 0, 0), 0
    for r in range(h):
        row = covered[r]
        for c in range(w):
            heights[c] = 0 if row[c] else heights[c] + 1
        stack = []
        for c in range(w + 1):
            cur = heights[c] if c < w else 0
            start = c
            while stack and stack[-1][1] > cur:
                idx, hgt = stack.pop()
                a = hgt * (c - idx)
                if a > best_a:
                    best_a = a
                    best = (r - hgt + 1, idx, r, c - 1)
                start = idx
            stack.append((start, cur))
    return best, best_a


def _figs_from_boxes(boxes_frac, aspect_wh):
    """由该页 det 文字框（0-1 分数）求"非文字大块"，返回 [(x0,y0,x1,y1) 分数]。"""
    GRID = _i("V6_FIG_GRID", 48)
    MIN_AREA = _f("V6_FIG_MIN_AREA", 0.10)
    MIN_SIDE = _f("V6_FIG_MIN_SIDE", 0.15)
    ASP_MIN = _f("V6_FIG_ASPECT_MIN", 0.25)
    ASP_MAX = _f("V6_FIG_ASPECT_MAX", 4.0)
    PAD = 1
    gh = GRID
    gw = max(8, int(round(GRID * aspect_wh)))
    cov = np.zeros((gh, gw), dtype=bool)
    for q in boxes_frac or []:
        xs = [p[0] for p in q]
        ys = [p[1] for p in q]
        c0 = int(min(xs) * gw) - PAD
        c1 = int(np.ceil(max(xs) * gw)) + PAD
        r0 = int(min(ys) * gh) - PAD
        r1 = int(np.ceil(max(ys) * gh)) + PAD
        cov[max(0, r0):min(gh, r1), max(0, c0):min(gw, c1)] = True
    (r0, c0, r1, c1), area = _max_empty_rect(cov)
    if area <= 0:
        return []
    if area / float(gh * gw) < MIN_AREA:
        return []
    hf = (r1 - r0 + 1) / float(gh)
    wf = (c1 - c0 + 1) / float(gw)
    if hf < MIN_SIDE or wf < MIN_SIDE:
        return []
    asp = wf / max(1e-6, hf)
    if asp < ASP_MIN or asp > ASP_MAX:
        return []
    return [(c0 / float(gw), r0 / float(gh), (c1 + 1) / float(gw), (r1 + 1) / float(gh))]


def archive_book(pdf_path, ext, hash_, low_pages, want_pages=True, want_figs=True, page_boxes=None):
    out = {"pages": {}, "figs": {}}
    if (ext or "").lower() != ".pdf":
        return out
    MAX_DIM = _i("V6_ASSET_MAX_DIM", 1600)
    Q = _i("V6_ASSET_JPEG_Q", 85)
    MIN_AREA = _f("V6_FIG_MIN_AREA", 0.10)
    SKIP_FULL = _f("V6_FIG_SKIP_FULL", 0.75)
    MIN_PX = _i("V6_FIG_MIN_PX", 140)
    BLANK_STD = _f("V6_PAGE_BLANK_STD", 3.0)
    MAX_ASPECT = _f("V6_FIG_MAX_ASPECT", 12.0)
    FIG_MIN_STD = _f("V6_FIG_MIN_STD", 15.0)
    FIG_MIN_EDGE = _f("V6_FIG_MIN_EDGE", 2.0)
    MAX_FIGS = _i("V6_FIG_MAX_PER_BOOK", 400)

    doc = pdfium.PdfDocument(pdf_path)
    try:
        n = len(doc)
        low = set(int(i) for i in low_pages if 0 <= int(i) < n)
        plan = {}
        if want_figs:
            for i in range(n):
                try:
                    pg = doc[i]
                    pw, ph = pg.get_size()
                    pa = max(1e-6, float(pw) * float(ph))
                    c1 = []
                    for o in pg.get_objects():
                        if type(o).__name__ != "PdfImage":
                            continue
                        try:
                            x0, y0, x1, y1 = o.get_bounds()
                            px = o.get_px_size()
                        except Exception:
                            continue
                        w = abs(x1 - x0)
                        h = abs(y1 - y0)
                        if w < 2 or h < 2:
                            continue
                        frac = (w * h) / pa
                        if frac < MIN_AREA or frac >= SKIP_FULL:
                            continue
                        if px and (px[0] < MIN_PX or px[1] < MIN_PX):
                            continue
                        if max(w / max(1e-6, h), h / max(1e-6, w)) > MAX_ASPECT:
                            continue
                        c1.append(("obj", (x0, y0, x1, y1)))
                    c2 = []
                    if page_boxes and i in page_boxes:
                        c2 = [("box", r) for r in _figs_from_boxes(page_boxes[i], float(pw) / max(1.0, float(ph)))]
                    if c1 or c2:
                        plan[i] = c1 + c2
                except Exception:
                    continue
        need = set(plan) | (low if want_pages else set())
        seen = {}
        for i in sorted(need):
            try:
                pg = doc[i]
                pw, ph = pg.get_size()
                scale = min(2.0, MAX_DIM / max(1.0, max(pw, ph)))
                bmp = pg.render(scale=scale)
                arr = bmp.to_numpy()
                arr = np.ascontiguousarray(arr[..., [2, 1, 0]]) if (arr.ndim == 3 and arr.shape[2] == 4) else np.ascontiguousarray(arr)
                try:
                    bmp.close()
                except Exception:
                    pass
                ah, aw = arr.shape[0], arr.shape[1]
                g = arr.mean(axis=2) if arr.ndim == 3 else arr
                blank = float(g.std()) < BLANK_STD
                if want_pages and i in low and not blank:
                    d = os.path.join(IMG_ROOT, "pages", hash_[:2], hash_)
                    os.makedirs(d, exist_ok=True)
                    fp = os.path.join(d, f"p{i+1:04d}.jpg")
                    Image.fromarray(arr).save(fp, quality=Q, optimize=True)
                    out["pages"][i] = _rel(fp)
                if want_figs and i in plan:
                    got = []
                    for kind, bd in plan[i]:
                        if len(got) >= 12:
                            break
                        if kind == "obj":
                            x0, y0, x1, y1 = bd
                            X0 = max(0, int(round(min(x0, x1) * scale)))
                            X1 = min(aw, int(round(max(x0, x1) * scale)))
                            Y0 = max(0, int(round((ph - max(y0, y1)) * scale)))
                            Y1 = min(ah, int(round((ph - min(y0, y1)) * scale)))
                        else:
                            fx0, fy0, fx1, fy1 = bd
                            X0 = max(0, int(round(fx0 * aw)))
                            X1 = min(aw, int(round(fx1 * aw)))
                            Y0 = max(0, int(round(fy0 * ah)))
                            Y1 = min(ah, int(round(fy1 * ah)))
                        if X1 - X0 < 24 or Y1 - Y0 < 24:
                            continue
                        crop = arr[Y0:Y1, X0:X1]
                        if float(crop.mean()) > 250 and float(crop.std()) < BLANK_STD:
                            continue
                        # 2026-09-17 内容检查: 真插图必须有结构(灰度 std + 边缘密度), 挡纸张纹理/空白块
                        cg = crop.mean(axis=2) if crop.ndim == 3 else crop
                        if float(cg.std()) < FIG_MIN_STD:
                            continue
                        _eg = (float(np.abs(np.diff(cg, axis=0)).mean())
                               + float(np.abs(np.diff(cg, axis=1)).mean())) / 2.0
                        if _eg < FIG_MIN_EDGE:
                            continue
                        hh = hashlib.md5(np.ascontiguousarray(crop[::4, ::4])).hexdigest()
                        if hh in seen:
                            continue
                        seen[hh] = 1
                        d = os.path.join(IMG_ROOT, "figs", hash_[:2], hash_)
                        os.makedirs(d, exist_ok=True)
                        fp = os.path.join(d, f"p{i+1:04d}_{len(got)+1}.jpg")
                        Image.fromarray(crop).save(fp, quality=Q, optimize=True)
                        got.append(_rel(fp))
                        if sum(len(v) for v in out["figs"].values()) + len(got) >= MAX_FIGS:
                            break
                    if got:
                        out["figs"][i] = got
                pg.close()
            except Exception:
                continue
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return out

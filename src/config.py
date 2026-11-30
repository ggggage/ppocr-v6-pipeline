#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config.py - 知识库 v2 全局配置 + 硬件探测
============================================
纯 CPU 阶段(P0/P1)不依赖本文件中的 GPU 探测结果, 但 GPU 阶段(P2/P3)会用它
来自适应选择模型/后端/批大小。

硬件基线(当时确定): 22GB 级 GPU（Turing, sm_75）
   - 22GB 显存可跑: MinerU hybrid(VLM) 后端、bge-m3 嵌入、PaddleOCR 大 batch
当前机器实测: 特斯拉 P4 8GB (sm_61) → 运行时自动降级
"""
import json
import os
import re
import shutil
import subprocess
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

# ---------------- 路径 ----------------
# 支持环境变量覆盖(便于小批量测试 / 换盘迁移)
SRC = os.environ.get("KB_SRC", BOOKSRC)
DST = os.environ.get("KB_DST", KBDATA)

# 复用 v1 的 mineru venv(已装 torch/pypdf/pypandoc/mobi/docx/bs4 等)
VENV = VENV_MINERU
PY = os.path.join(VENV, "Scripts", "python.exe")
MINERU = os.path.join(VENV, "Scripts", "mineru.exe")

WORK_DIR = os.path.join(DST, "_work")      # 队列/日志/断点
TEXT_DIR = os.path.join(DST, "text")        # 纯文本正文
OCR_DIR = os.path.join(DST, "ocr")          # OCR 结果
META_DIR = os.path.join(DST, "meta")        # 每本元数据 json
SUMMARY_DIR = os.path.join(DST, "summary")  # AI 摘要
IMAGE_DIR = os.path.join(DST, "images")     # 封面/插图
FORMULA_DIR = os.path.join(DST, "formula")  # 公式增强(MinerU 输出的 md/LaTeX)
DB_PATH = os.path.join(DST, "kb.db")

# ---------------- 日志 ----------------
LOG_DIR = os.path.join(WORK_DIR, "logs")


def _reconfigure_stdio():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_reconfigure_stdio()


# ---------------- 文件格式 ----------------
# 可直接抽文本(纯 CPU 秒级)
TEXT_FORMATS = {".pdf", ".epub", ".docx", ".mobi", ".azw3", ".azw",
                ".html", ".htm", ".rtf", ".txt"}
# 纯图片 → OCR
IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".bmp", ".webp"}
# 需先解包/转换(部分可直抽, 走 pandoc/7z)
ARCHIVE_FORMATS = {".zip", ".rar", ".7z", ".cbz", ".cbr"}
# 已知但默认跳过(工具链复杂/非文本)
SKIP_FORMATS = {".mp3", ".m4a", ".mp4", ".caj", ".djvu", ".doc", ".ppt",
                ".xls", ".xlsx", ".pptx", ".flac", ".wav", ".avi", ".mkv",
                ".mov", ".wmv", ".mobi"} - {".mobi"}  # mobi 已支持, 见下

# 明确排除(音视频等非文本媒体, 不进入知识库正文)
EXCLUDED_FORMATS = {
    ".mp3", ".m4a", ".flac", ".wav", ".aac", ".ogg", ".mp4", ".avi",
    ".mkv", ".mov", ".wmv", ".flv", ".webm", ".m4v", ".torrent",
    ".iso", ".exe", ".dll", ".bin", ".dat", ".log",
}

# 已知但 v2 默认不处理(会记录为 skipped, 不报 failed)
UNHANDLED_FORMATS = {
    ".doc", ".ppt", ".xls", ".xlsx", ".pptx", ".caj", ".djvu",
    ".rar", ".zip", ".7z", ".cbz", ".cbr",
}

# 有文字层的 PDF 直抽; 其余走 OCR。以下扩展进入 OCR 候选
OCR_FORMATS = IMAGE_FORMATS

# ---------------- 校验阈值 ----------------
MIN_TEXT_CHARS = 60            # 抽取正文低于此字符数视为失败/空
VALID_CHAR_RATIO_MIN = 0.6     # 有效字符率阈值(用于置信度, 非硬失败)
MAX_ATTEMPTS = 3               # 单文件重试次数(含策略升级)
SCAN_SAMPLE_PAGES = 6          # PDF 判定文本层时的抽样页数
TEXT_LAYER_PAGE_THRESHOLD = 30  # 抽样页平均字符数 >= 此值 → 判定有文字层

# 分片: 每 300 个文件写一次断点/重建索引
CHUNK_SIZE = 300

# FTS 正文采样(每本用于全文索引的字符数, 控索引体积; 全量正文走 text/ 目录 ripgrep)
FTS_BODY_SAMPLE = 20000

# ---------------- 并发(纯 CPU) ----------------
CPU_WORKERS = 8                # 文本抽取进程数(10C20T 机器, 留余量给 I/O)


# ============================================================
#  GPU 探测(仅 GPU 阶段调用; 失败不抛异常, 降级 CPU)
# ============================================================
_gpu_cache = None


def detect_gpu():
    """返回 dict: {name, vram_mb, driver, cc, cuda_ok, torch_cuda}。
    探测失败返回 None 字段而非抛异常。"""
    global _gpu_cache
    if _gpu_cache is not None:
        return _gpu_cache
    info = {"name": None, "vram_mb": 0, "driver": None, "cc": None,
            "cuda_ok": False, "torch_cuda": False}
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            out = subprocess.run(
                [nvsmi, "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15)
            if out.returncode == 0 and out.stdout.strip():
                parts = [p.strip() for p in out.stdout.strip().split(",")]
                if len(parts) >= 3:
                    info["name"] = parts[0]
                    info["vram_mb"] = int(re.sub(r"\D", "", parts[1]) or 0)
                    info["driver"] = parts[2]
        except Exception:
            pass
    # torch CUDA 是否可用
    try:
        import torch
        if torch.cuda.is_available():
            info["torch_cuda"] = True
            cap = torch.cuda.get_device_capability(0)
            info["cc"] = f"{cap[0]}.{cap[1]}"
    except Exception:
        pass
    info["cuda_ok"] = info["torch_cuda"]
    _gpu_cache = info
    return info


def model_plan():
    """按显存选择嵌入模型 / OCR 后端 / MinerU 后端。"""
    g = detect_gpu()
    vram = g.get("vram_mb", 0) or 0
    plan = {
        "gpu": g,
        "embed_model": "BAAI/bge-small-zh-v1.5",
        "embed_dim": 512,
        "ocr_backend": "paddleocr",
        "mineru_backend": "pipeline",   # CPU pipeline; 22GB 才用 hybrid(VLM)
        "ocr_batch": 4,
    }
    if vram >= 12000:
        plan["embed_model"] = "BAAI/bge-m3"
        plan["embed_dim"] = 1024
        plan["mineru_backend"] = "hybrid"   # VLM 后端, 公式/排版还原强
        plan["ocr_batch"] = 16
    elif vram >= 8000:
        plan["embed_model"] = "BAAI/bge-small-zh-v1.5"
        plan["embed_dim"] = 512
        plan["mineru_backend"] = "pipeline"
        plan["ocr_batch"] = 8
    return plan


# ---------------- 公式/置信度相关常量 ----------------
# 公式密度检测: 数学符号 / LaTeX 标记 / 希腊字母
MATH_SYMBOLS = set(
    "∑∫∏∂∇√∞≈≠≤≥±×÷→←↑↓∈∉⊂⊆∪∩¬∧∨⊕⊗"
    "∮∯∰∱∳≃≅≢≪≫≤≥≦≧⊥∥∠△▽◇○□△"
    "αβγδεζηθικλμνξοπρστυφχψω"
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
    "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹"
    "½⅓¼¾⅛⅝⅞"
)
LATEX_RE = re.compile(
    r"\\[a-zA-Z]+|\$[^$]+\$|\\\(|\\\)|\\\[|\\\]|\^\{|\_\{|\\frac|\\sqrt|\\sum|\\int")
GREEK_RE = re.compile(r"[\u0370-\u03ff]")


def formula_density(text):
    """公式密度 ∈ [0,1]。基于 LaTeX 标记 + 数学符号 + 希腊字母占比。"""
    if not text:
        return 0.0
    n = len(text)
    latex_hits = len(LATEX_RE.findall(text))
    math_chars = sum(1 for ch in text if ch in MATH_SYMBOLS)
    greek = len(GREEK_RE.findall(text))
    # 每个 LaTeX 命令计 3 个符号当量
    density = (latex_hits * 3 + math_chars + greek) / max(n, 1)
    return round(min(density, 1.0), 4)


def valid_char_ratio(text):
    """有效字符率: 字母/数字/CJK/常见标点 占全部非空白字符的比例。"""
    if not text:
        return 0.0
    total = 0
    valid = 0
    for ch in text:
        if ch.isspace():
            continue
        total += 1
        if ch.isalnum() or ch in "，。、；：？！「」『』（）《》〈〉—…·""''-—_=+*/.,;:!?()[]{}|\\/<>#%@&~^":
            valid += 1
    if total == 0:
        return 0.0
    return round(valid / total, 4)


def load_config_override():
    """允许在 DST 下放 kb_config.json 覆盖默认值。"""
    p = os.path.join(DST, "kb_config.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


# ============================================================
#  特殊书籍路由(古籍扫描 / 公式密集)
# ============================================================
# 古籍识别(影印/线装/刻本/中医古籍等): 竖排繁体+异体字, 普通 OCR 失真严重
GUJI_RE = re.compile(
    r"古籍|古本|孤本|善本|影印|线装|刻本|抄本|拓片|碑帖|卷子|竹简|帛书|"
    r"四库全书|道藏|永乐大典|古今图书集成|资治通鉴|伤寒|金匮|内经|灵素|"
    r"本草|医经|瘟疫论|温病|临证指南|寿世保元|景岳全书|幼科|妇科|眼科|"
    r"脉经|难经|素问|灵枢", re.I)

# 公式密集: 公式密度超过此阈值 → 路由 MinerU 公式识别(避免线性化失真)
FORMULA_DENSITY_THRESHOLD = 0.05
# 标题/文件名含这些词 → 强制公式增强(即使密度未达阈值)
FORMULA_TITLE_HINTS = [
    "数学", "物理", "公式", "习题", "高等数学", "微积分", "线性代数",
    "概率论", "数理", "力学", "电磁", "量子", "电路", "信号与系统",
    "复变函数", "积分变换", "工程数学", "拓扑", "泛函", "微分方程",
    "证明", "定理", "推导", "随机过程", "数理统计", "离散数学",
    "高等代数", "偏微分", "常微分", "数值分析", "计算方法", "运筹学",
    "最优化", "自动控制", "控制理论", "代数", "几何",
]


def is_ancient(title, relpath=""):
    """判定是否古籍(用于特殊 OCR 路由)。"""
    return bool(GUJI_RE.search((title or "") + " " + (relpath or "")))


def needs_formula(title, relpath="", density=0.0):
    """判定是否需公式增强: 密度超阈值 或 标题命中公式提示词。"""
    if density >= FORMULA_DENSITY_THRESHOLD:
        return True
    t = (title or "") + " " + (relpath or "")
    return any(k in t for k in FORMULA_TITLE_HINTS)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stage2_pipe1.py - 单 worker 多阶段流水线 OCR (v6fp16 引擎)
============================================================
架构: 渲染子进程 → 7 阶段线程流水线, 每阶段最多 1 个 CPU 线程。
GPU 调度: 先完成 5 个 det, 然后交替 det/rec (先 5 det 积累, 之后严格交替)。
固定 det 输入形状 [1,3,960,960] (pad), 启动时预热全部形状 → 无 cuDNN 搜索。

队列图:
  render_proc → [rendered_q] → det_prep_thread → [det_in_q]
  → GPU_executor → [det_out_q] → det_post+crop_thread → [crop_q]
  → rec_prep_thread → [rec_in_q] → GPU_executor → [rec_out_q]
  → rec_decode_thread → result_q

原图随 det_in_q/det_out_q 传递 (不缓存), det_post 裁剪后释放。

用法:
  python stage2_pipe1.py --limit 500
  python stage2_pipe1.py --limit 3 --bench   # 测速
"""
import argparse
import importlib.util
import multiprocessing as mp
import os
import queue
import shutil
import sys
import threading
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

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# 页级断点模块(2026-10-01 新增)。节点侧可能未同步该文件 —— 缺失时自动降级为
# "无断点"而不是 ImportError(否则整个流水线起不来)。
# 注意: 降级桩必须提供与真模块**同名同签名**的接口。2026-10-02 踩过一次坑:
#   桩漏了 Ckpt 类 → 每本书在 ckpt_open 抛 AttributeError → 节点一本书都跑不成。
try:
    import checkpoint
except Exception:                                    # noqa: BLE001
    class _NoCkptCkpt(object):
        """checkpoint.Ckpt 的空实现(不做任何落盘)。"""

        def __init__(self, digest=None, bid=None, npages=None, enabled=None):
            self.digest = digest
            self.bid = bid
            self.npages = npages
            self.enabled = False
            self.pages_written = 0
            self.path = ""

        def open(self, *a, **k):
            return False

        def page(self, idx=None, text=None, conf=None):
            return False

        def close(self, aborted=None):
            pass

        def finish_ok(self):
            return True

    class _NoCkpt(object):
        ENABLED = False
        FSYNC = False
        STALE_AFTER_S = 180
        VERSION = 1
        Ckpt = _NoCkptCkpt          # <<< 关键: 与真模块同名

        @staticmethod
        def ckpt_dir():
            return ""

        @staticmethod
        def ledger_path(digest):
            return ""

        @staticmethod
        def discard(digest, retries=3):
            return True

        @staticmethod
        def scan_stale(stale_after_s=180):
            return []

        @staticmethod
        def recover_stale(db=None, stale_after_s=180, also_delete_txt=True, log=None):
            return {"found": 0, "discarded_books": 0, "discarded_pages": 0,
                    "requeued": 0, "failed": 0, "skipped_active": 0,
                    "deleted_txt": 0, "activated": 0}

    checkpoint = _NoCkpt()
    print("[ckpt] checkpoint.py 不存在 → 页级断点已降级为关闭", flush=True)

import config
import db
from common import get_logger, page_marker, shard_path, valid_char_ratio

log = get_logger("pipe1")

_TOOLS = os.environ.get("V6_TOOLS_DIR", os.path.join(_PKG_ROOT, "src", "engine"))
# 2026-09-09: 后端可切换 V6_ENGINE=fp16(默认, ORT-CUDA/V100) | ov(OpenVINO, 核显/DG1)
_ENGINE_FILE = "v6ov_engine.py" if os.environ.get("V6_ENGINE", "fp16") == "ov" else "v6fp16_engine.py"
# 2026-09-29: 支持环境变量覆盖(不设时=原默认, 零行为改动) —— 供远程节点在本地盘跑同一套代码
_ENGINE_PATH = os.environ.get("V6_ENGINE_PATH", os.path.join(_TOOLS, _ENGINE_FILE))

# 2026-09-03 22:26: det_post(crop) 阶段单核满载卡点优化。
# cv2 warpPerspective 释放 GIL → 多线程并行裁剪可真正吃多核。
# 2026-09-04 13:52: 常驻池在 engine 内(CROP_POOL_WORKERS=8), 所有裁剪走并行,
# 不再按 box 数切串行(池空闲线程零成本, 常驻避免每页建池抖动)。
CROP_MIN_BOXES = 2

# 2026-09-15 爆内存修复: GPU 执行器在途缓冲加硬上限(背压)。
# 现象: 超密书(数学辞海类 121 行/页)时 rec 入队速度 >> GPU 消费 → rec_pending 无上限膨胀
# (实测进程 RSS 2.5 分钟涨到 31GB ≈ 200MB/s) → 系统内存爆掉。
# 加背压: 达上限就不再从上游队列抽取, 压力回溯到 crop_q/rec_in_q 使上游阻塞, 不丢任务。
REC_PENDING_MAX = int(os.environ.get("V6_REC_PENDING_MAX", "64"))
DET_PENDING_MAX = int(os.environ.get("V6_DET_PENDING_MAX", "96"))

# 2026-09-10 A/B: det 形状桶化(V6_DET_BUCKET=1) —— 按内容尺寸补零到 32 对齐桶,
# 而非固定 960x960(实测样本页内容 960x640, 固定补零白算 33.3% 面积)。
#
# 2026-10-02 实测结论: **该优化会静默损坏检测结果, 已默认禁止**, 必须再加
# V6_DET_BUCKET_FORCE=1 才允许开启。
#   证据(book 40877, scale 3.0, 400 页, 其余参数与生产完全一致):
#     质量: 与"方形 960 画布"基线逐页对比, 仅 9.7% 页完全一致, 49% 字符不同。
#           超宽折页(渲染 7318x2608 → det 输入 352x960)检出框由 9 个掉到 2 个 → 大面积漏检;
#           而 960x352 / 960x736 这类页两模式结果一致 → 说明是"内容高度远小于 960"时出问题。
#     可复现: 桶化两次运行 400 页 100% 逐字一致(不是随机抖动)。
#     已排除: ① ORT 内存复用(关掉 mem pattern 后质量差异不变)
#             ② 坐标换算(det 输出为 stride-1 同尺寸, 两种补零的 fx/fy 推导都自洽)
#     速度: 3.57 vs 3.10 页/s(+15%), 但那是"少检出文字"换来的, 不可用。
# 对照组(仅改队列深度)400 页 100% 一致, 证明上述对比方法本身可靠。
_DET_BUCKET_RAW = os.environ.get("V6_DET_BUCKET", "0") == "1"
DET_BUCKET_FORCE = os.environ.get("V6_DET_BUCKET_FORCE", "0") == "1"
if _DET_BUCKET_RAW and not DET_BUCKET_FORCE:
    log.warning("[det-bucket] V6_DET_BUCKET=1 已被禁用: 2026-10-02 实测会静默漏检"
                "(超宽折页检出框 9→2, 400 页仅 9.7% 一致)。确需复现请同时设 V6_DET_BUCKET_FORCE=1")
    DET_BUCKET = False
else:
    DET_BUCKET = _DET_BUCKET_RAW


def _det_pad_shape(H, W):
    """返回 det 输入补零后的 (padH, padW)。默认固定 960x960; 桶化模式为 32 对齐。"""
    if not DET_BUCKET:
        return 960, 960
    ph = min(960, max(32, ((H + 31) // 32) * 32))
    pw = min(960, max(32, ((W + 31) // 32) * 32))
    return ph, pw

# 2026-09-06: 跨书预渲染 + 队列加深 + 各 CPU 阶段 8 线程。
# PRERENDER_TAIL: 当前书"渲染完成且剩余在途页 ≤ 此值"时, 主线程现场 spawn 下一本的
# 8 个渲染进程写入独立流(下一本 _run_book 直接消费) → 消除书间 GPU 空窗。
# CPU_STAGE_THREADS: det_prep/rec_prep 各用 8 线程池(cv2/numpy 释放 GIL, 可吃多核),
# 与渲染 8 进程 + crop 池 8 线程 + OMP 8 统一为每 CPU 阶段 8 核。
# 内存代价: 预渲染流最多缓存 RENDER_Q_MAX 页原图, 机器 63.8GB 可接受。
PRERENDER_TAIL = int(os.environ.get("V6_PRERENDER_TAIL", "100"))  # 剩余在途页阈值(可调)
# 2026-11-09 历史事故: 常驻渲染进程池（限并发）。默认关，开时用 V6_RENDER_POOL=1。
# 动机: 每本书各 spawn 8 个渲染进程，两本书同时渲染就变成 16 个进程抢 CPU（历史事故 实测净负）。
# 池化后进程数固定，书只是"任务来源"，并发上限由 V6_RENDER_POOL_SIZE 决定。
V6_RENDER_POOL = os.environ.get("V6_RENDER_POOL", "0") == "1"
V6_RENDER_POOL_SIZE = int(os.environ.get("V6_RENDER_POOL_SIZE", "8"))
V6_RENDER_POOL_WINDOW = int(os.environ.get("V6_RENDER_POOL_WINDOW", "16"))
# 历史事故: 页面像素封顶（长边）。巨页书按 2.0 渲会到 1GB+/页；det 只用 960。
RENDER_MAX_PX = int(os.environ.get("V6_RENDER_MAX_PX", "5000"))
# 2026-09-11 队列容量按实测重新标定(见 归档说明/queue 报告):
#  每页字节: 渲染 RGB ≈6MB; det_in 携 RGB+补零 fp32 ≈17MB; det_out 携 RGB+prob ≈10MB;
#  rec_in 批 ≈13MB; rec_out logits 72~215MB(大, 容量保持小)
#  实测在途页峰值 ≈114, 队列占用恒≈0 → 增大为余量/突发保护(非速度提升)
#  V6_QUEUE_SCALE 可整体缩放(默认 1.0)
Q_SCALE = float(os.environ.get("V6_QUEUE_SCALE", "1.0") or 1.0)
# 2026-09-15: 按书大小动态队列 —— 超级大书降 50%(防内存峰值), 普通书保持基准(=昨天档位)
BIG_BOOK_PAGES = int(os.environ.get("V6_BIG_BOOK_PAGES", "1200"))
BIG_BOOK_SCALE = float(os.environ.get("V6_BIG_BOOK_SCALE", "0.5") or 0.5)
# 2026-09-17: 在途内存预算(字节级背压, 默认关=0) —— 单页 RGB 数组 1.9~122MB 差 60 倍,
#   槽位队列(bufq 240 + rendered 192 + det_in 192 + det_out 192)完全无法约束内存:
#   书 9515(117MB/页) ≈165 页在途 ×137MB ≈ 22.6GB → 2026-09-16 18:55 触发 20GB 内存看门狗。
#   机制: 渲染子进程在 bufq.put 前 acquire(arr.nbytes), _det_post 裁完页(弃引用)后 release。
#   正常书(≈6MB/页)的额度(预算/6MB ≈ 500 页)远大于实际在途(≈160 页) → 完全不改行为;
#   巨页书自动被压到 预算/单页字节 ≈ 25 页在途 → 内存有界。零精度(只改背压时序, 不改任何像素/批语义)。
MEM_BUDGET_MB = int(os.environ.get("V6_MEM_BUDGET_MB", "0") or 0)
MEM_BUDGET = MEM_BUDGET_MB * 1048576
MEM_WAIT_S = float(os.environ.get("V6_MEM_WAIT_S", "120") or 120)
# 2026-09-29: 记账系数 —— 渲染子进程每页的真实占用 ≈ 3×arr.nbytes:
#   pypdfium2 bitmap 原生缓冲 + to_numpy 视图 + 通道重排(BGRA→RGB)临时拷贝。
#   旧代码只记 arr.nbytes → 预算 6144MB 记的是 675MB/页, 实际占 ~2GB/页;
#   8 个渲染进程 → 实测单进程冲到 21GB 被内存看门狗杀(超大页扫描件 1720 页, 每页 675MB,
#   跑了 5 小时零产出)。系数默认 3(可 V6_MEM_FACTOR=1 关闭)。零精度: 只改记账口径。
MEM_FACTOR = float(os.environ.get("V6_MEM_FACTOR", "3") or 3)
# 2026-11-01 历史事故: 归档线程串行化(后台异步, 同时最多 1 个在跑), 避免多本归档叠加内存
_ARCH_SEM = threading.Semaphore(1)
# 2026-11-05 方案 A: 批内按宽度降序 + 解码后按 pos 还原阅读序（默认开；V6_REC_SORT=0 关闭）
REC_SORT = os.environ.get("V6_REC_SORT", "1") not in ("0", "false", "False")
# 2026-09-17 仅用于诊断/回归 A/B: 置 1 时恢复旧的"位置计数"seq(会丢批) —— 生产永远不开
LEGACY_REC_SEQ = os.environ.get("V6_REC_SEQ_LEGACY") == "1"


def _mem_new(ctx):
    """新建在途内存记账(跨进程: 渲染子进程 acquire, 主进程 _det_post release)。"""
    if MEM_BUDGET <= 0:
        return None
    try:
        return [ctx.Lock(), ctx.Value("q", 0, lock=False)]
    except Exception:
        return None


def _mem_acquire(mem, n, tag=""):
    """占用 n 字节额度(内部按 MEM_FACTOR 放大到真实占用); 无额度则自旋等待。"""
    if mem is None or n <= 0:
        return
    n = int(n * MEM_FACTOR)
    lock, val = mem
    if n > MEM_BUDGET:
        lock.acquire()
        try:
            val.value += n
        finally:
            lock.release()
        return
    t0 = time.time()
    while True:
        lock.acquire()
        try:
            cur = val.value
            if cur == 0 or cur + n <= MEM_BUDGET:
                val.value = cur + n
                return
        finally:
            lock.release()
        if time.time() - t0 > MEM_WAIT_S:
            # 2026-09-29: 放行改为**有界**(硬上限 2×预算)。
            #   事故: 超大页扫描件(1720页, 单页渲染 675MB), 8 个渲染子进程各自等到 180s 后无界放行
            #   → 在途无上限 → RSS 冲到 20GB → 内存看门狗每 11 分钟杀一次, 生产停摆 5 小时。
            #   现在: 在途 ≤ 2×预算(6144MB→12.3GB) 才放行; 否则继续等(det_post 裁完页会归还额度)。
            ok = False
            lock.acquire()
            try:
                if val.value + n <= 2 * MEM_BUDGET:
                    val.value += n
                    ok = True
            finally:
                lock.release()
            # 2026-09-27: 写 stderr(不是主日志) —— 渲染子进程的这条告警曾持续刷新日志, 使看门狗
            # 的"日志停滞"判据失效(父进程已卡死却不被回收)。stderr 落到 .err 文件, 不影响主日志心跳。
            if ok:
                print(f"[mem] acquire {n/1e6:.0f}MB wait>{MEM_WAIT_S:.0f}s bypass {tag}", file=sys.stderr, flush=True)
                return
            print(f"[mem] acquire {n/1e6:.0f}MB HARD-CAP(2x={2*MEM_BUDGET_MB}MB) 继续等待 {tag}", file=sys.stderr, flush=True)
            t0 = time.time()
            continue
        time.sleep(0.004)


def _mem_release(mem, n):
    """归还 n 字节额度(与 _mem_acquire 同一放大系数)。"""
    if mem is None or n <= 0:
        return
    n = int(n * MEM_FACTOR)
    lock, val = mem
    lock.acquire()
    try:
        val.value = max(0, val.value - n)
    finally:
        lock.release()


def _qcap(n, scale=None):
    s = Q_SCALE if scale is None else scale
    return max(4, int(round(n * s)))


def _book_scale(npages):
    """按书页数返回队列缩放系数: 超级大书→0.5, 其余→1.0。"""
    try:
        if npages and int(npages) >= BIG_BOOK_PAGES:
            return BIG_BOOK_SCALE
    except Exception:
        pass
    return 1.0


def _db_pages(bid):
    """快查询书页数(用于建队列前定缩放); 失败返回 0。"""
    try:
        import sqlite3 as _sq
        c = _sq.connect(config.DB_PATH)
        r = c.execute("SELECT pages FROM books WHERE id=?", (int(bid),)).fetchone()
        c.close()
        return (r[0] or 0) if r else 0
    except Exception:
        return 0


RENDER_Q_MAX = _qcap(160)  # 渲染 mp 队列容量(预渲染流同用); 实测 107 从未满, 128→160 提升书间余量
CPU_STAGE_THREADS = int(os.environ.get("V6_CPU_STAGE_THREADS", "8"))  # det_prep/rec_prep 线程池(2026-09-16 可调)
PREP_END = object()       # 跨书预渲染流结束哨兵(crew → 下一本 GPU det 输入)

# ============================================================================
# 2026-10-01 收尾抢救 (salvage-on-hang) —— 根治"跑了一整本却什么都不留"
# ----------------------------------------------------------------------------
# 现场(book 12067, 37018 页, 节点 RTX2070):
#   4 次跑完一整轮, 每次 entry=prep=det=37018 全通, 但 post=rp=3688x —— 最后 133~137 页
#   死在 det_post→rec 这一段, 触发下面 `os._exit(1)`; 而 _run_book 此时 return None,
#   父进程**收不到书结束信号** → 已经算好的 3688x 页(99.6%)全部丢弃 → 队列行不动 →
#   下次重启又重跑同一本 → 单本书累计空转 19.7h。
#
# 修复原则: 卡死时**先结账, 再退出**。宁可落一本"缺 N 页且带告警标记"的书并明确记账,
# 也绝不静默丢弃整轮 3.8 小时的成果。
#   V6_SALVAGE=0            关闭抢救(仅 A/B 对照, 恢复旧行为)
#   V6_SALVAGE_MAX_FRAC     允许抢救的最大缺页比例(默认 0.5 = 50%, 见下)
#   V6_SALVAGE_MIN_FRAC     成果下限, 低于此比例视为没算成, 直接判失败(默认 0.5 = 50%)
#   V6_SALVAGE_MAX_PAGES    允许抢救的最大绝对缺页数(默认 2000)
# 2026-10-03 把 MAX_FRAC 从 0.02 放宽到 0.5:
#   事故: 辞海第六版插图本(43306/43308)在 ~69% 处卡死, 缺口 31% > 2% → "不抢救, 判失败重排"
#   → 该分支原本 `os._exit(1)` 硬杀 worker, result_q 里的 err 消息常常来不及送达 →
#   父进程只看到"进程中断" → ckpt 恢复再入队 → **同一本必然复现, 各失败 4 次, 每本白烧 ~2.5h**,
#   而 553 页有效成果每次全丢。
#   现在: 只要 done ≥ MIN_FRAC(50%) 且缺口 ≤ MAX_PAGES(2000 页) 就**按实收落库**并打
#   `salvaged_short_N` 标签, 再由 `tools/fill_missing_pages.py` **定向补尾部缺页**
#   (约 6 s/页, 不走多线程收尾链, 因此不会复现卡死)。这条路的配套已经就位:
#   标签可检索、报告 §1.4 会做 salvaged_short_N ↔ salvage_filled_N 对账。
#   即"宁可先落 69%, 再确定性补 31%", 而不是"丢 100% 并期望重跑能成"。
V6_SALVAGE = os.environ.get("V6_SALVAGE", "1") not in ("0", "false", "False")
SALVAGE_MAX_FRAC = float(os.environ.get("V6_SALVAGE_MAX_FRAC", "0.5") or 0.5)
SALVAGE_MIN_FRAC = float(os.environ.get("V6_SALVAGE_MIN_FRAC", "0.5") or 0.5)
SALVAGE_MAX_PAGES = int(os.environ.get("V6_SALVAGE_MAX_PAGES", "2000") or 2000)

# 抢救后请求 worker **不再领新活**: 当前进程的流水线线程已处于不确定状态,
# 继续用它跑下一本有污染风险; 让 worker 干净退出, 由父进程重启一个新 worker。
_ABORT_WORKER = {"flag": False}

# 阶段线程收尾时的"等同伴"上限(秒)。原来是**无超时** wait(), 只要有一个同伴线程
# 提前异常退出(没领到自己的 END), 其余线程就永久挂死 → 整本成果被丢弃。
# 取 300s: 远大于正常收尾耗时(<1s), 又短于看门狗的 300s 日志龄阈值, 保证
# "线程先干净退出, 日志继续刷新", 不会把卡死甩给看门狗。
WAIT_END_S = float(os.environ.get("V6_WAIT_END_S", "300") or 300)

# 环境级故障熔断: 连续 FASTFAIL_N 本都在 FASTFAIL_SECS 秒内异常失败 → 停止领新活,
# 避免把整个队列批量判死(实测一次环境故障 19s 内把 465 本判成 failed)。
FASTFAIL_N = int(os.environ.get("V6_FASTFAIL_N", "5") or 5)
FASTFAIL_SECS = float(os.environ.get("V6_FASTFAIL_SECS", "60") or 60)


def _set_abort_worker(v=True):
    _ABORT_WORKER["flag"] = bool(v)


def _abort_requested():
    return bool(_ABORT_WORKER["flag"])


def _load_engine():
    spec = importlib.util.spec_from_file_location("v6fp16_engine", _ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.V6FP16Engine


# ============================================================
# 渲染子进程
# ============================================================
def _render_proc(path, scale, idx, n_procs, bufq, errq, mem=None):
    """渲染子进程(idx/n_procs 分片): 打开 PDF 后先拿总页数, 渲染自己的页区间。
    2026-09-04: 多进程并行渲染消除单核满载(pypdfium 单页渲染是 C 单线程,
    多进程各渲 1/n 页可吃多核)。每进程渲染完发 END。"""
    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(path)
        try:
            npages = len(pdf)
            errq.put(("n", npages))
            # 分片: 按页均分; 余数分配给前几个进程
            base = npages // n_procs
            rem = npages % n_procs
            start = idx * base + min(idx, rem)
            end = start + base + (1 if idx < rem else 0)
            for i in range(start, end):
                _held = 0   # 本页已占额度(失败路径需归还)
                try:
                    page = pdf[i]
                    # 2026-09-17: 按页框预估字节先占额度(再渲染) —— 防 8 个渲染子进程
                    # 同时各持一个巨页数组(实测最大 1.15GB/页)造成瞬时峰值。
                    est = 0
                    try:
                        _w, _h = page.get_size()
                        est = int(_w * scale) * int(_h * scale) * 3
                    except Exception:
                        est = 0
                    if est > 0:
                        _mem_acquire(mem, est, tag=f"pre p{i}")
                        _held = est
                    # 2026-09-16 优化①: 直取 numpy(免 PIL 中转 + convert 额外拷贝); 逐像素与 PIL 路径一致(已验)
                    # 2026-11-10 历史事故: 按页面像素封顶渲染。巨页书（MediaBox 写坏，如 8242x11694pt）
                    # 在 scale=2.0 下会渲出 23389x16484 = 1156MB/页、3-9.5s/页，把 bufq 堵成 0；
                    # 而 det 的 limit_side_len=960 根本用不到那个分辨率。
                    _scale = scale
                    if RENDER_MAX_PX > 0:
                        try:
                            _w, _h = page.get_size()
                            _long = max(_w, _h) * scale
                            if _long > RENDER_MAX_PX:
                                _scale = RENDER_MAX_PX / float(max(_w, _h))
                        except Exception:
                            _scale = scale
                    _bmp = page.render(scale=_scale)
                    _a = _bmp.to_numpy()
                    arr = np.ascontiguousarray(_a[..., [2, 1, 0]]) if (_a.ndim == 3 and _a.shape[2] == 4) else np.ascontiguousarray(_a)
                    _nb = int(arr.nbytes)
                    if _held > 0:
                        _d = _nb - _held
                        if _d > 0:
                            _mem_acquire(mem, _d, tag=f"post p{i}")
                        elif _d < 0:
                            _mem_release(mem, -_d)
                    else:
                        _mem_acquire(mem, _nb, tag=f"render p{i}")
                    _held = _nb
                    try:
                        _bmp.close()
                    except Exception:
                        pass
                    page.close()
                    bufq.put((i, arr))
                    _held = 0   # 所有权已交下游(_det_post 负责 release)
                except Exception as e:
                    # 2026-09-06 修复: 坏页不再让整个渲染子进程崩溃(否则丢整个分片尾段,
                    # 书 received<expected → 永不 finalize, 每次重启都重跑)。
                    # 改为发 ("ERR", i) 占位 → 下游按空页处理, 整本可正常收尾。
                    # 2026-09-17: 同时归还本页已占内存额度, 防记账泄漏。
                    _mem_release(mem, _held)
                    _held = 0
                    try:
                        errq.put(("err", f"page {i}: {e!r}"))
                    except Exception:
                        pass
                    try:
                        bufq.put(("ERR", i))
                    except Exception:
                        pass
        finally:
            pdf.close()
        bufq.put(("END", None))
    except Exception as e:
        try:
            errq.put(("err", repr(e)))
        except Exception:
            pass
        try:
            bufq.put(("END", None))
        except Exception:
            pass


# ============================================================
# 单书流水线
# ============================================================
def _spawn_renderers(ctx, path, scale, n_rp, bufq, errq, mem=None):
    """spawn n_rp 个渲染分片子进程, 返回进程列表。"""
    procs = [ctx.Process(target=_render_proc,
                         args=(path, scale, idx, n_rp, bufq, errq, mem),
                         daemon=True)
             for idx in range(n_rp)]
    for p in procs:
        p.start()
    return procs


def _read_npages(owner, errq):
    """等页数(任一渲染进程报的 npages 一致, 取第一个)。owner=None 时不判存活
    (预渲染流场景, 填充进程可能已退出但消息已入队)。"""
    while True:
        try:
            m = errq.get(timeout=60)
        except Exception:
            if owner is not None and not any(p.is_alive() for p in owner):
                raise RuntimeError("渲染子进程全部中断")
            continue
        if m[0] == "n":
            return m[1]
        if m[0] == "err":
            raise RuntimeError(f"渲染失败: {m[1]}")


def _qput_stop(q, item, stop, evt, bounded=False):
    """带停止信号的入队。

    2026-11-09 历史事故/历史事故 两段式：
      * bounded=True（只用于**哨兵** PREP_END）：队列满时约 1s 有界重试后放弃并告警。
        哨兵丢了不会让下游永久等待——消费者侧有"队列空 + rendered_done 已置位 ⇒ 流结束"兜底。
        这修掉了 历史事故 的环形等待（主等 done、crew 等满队列）。
      * bounded=False（**页数据**，默认）：保持原来的无限重试。
        页数据绝不能丢——第一版把页也做成有界重试，实测立刻丢了 20 个页项（13:40:38–39 日志），
        那种"用静默丢页换不死锁"的交易不接受。页侧若长期推不进去，交给看门狗的页停摆检测去暴露。
    """
    tries = 0
    while not stop.is_set():
        try:
            q.put_nowait(item)
            evt.set()
            return True
        except Exception:
            tries += 1
            if bounded and tries >= 5:          # 约 1s
                try:
                    log.warning("[qput_stop] 队列持续满(%d 次尝试)，放弃投递哨兵（下游用 done 兜底）" % tries)
                except Exception:
                    pass
                return False
            time.sleep(0.2)
    return False


def _make_prep_crew(eng, rawq, n_rp, detq):
    """预渲染 crew: CPU_STAGE_THREADS 个线程消费 rawq(下一本渲染原图),
    跑 det_preprocess, 输出 (i, arr, xp, shape) 到 detq(128 页缓冲, 紧贴 GPU det)。
    rawq 收齐 n_rp 个 END(渲染进程各发一个)后, 最后一人向 detq 放 PREP_END 并置 done。
    state['stop'] 置位后 crew 尽快退出(不补 END, 流被丢弃)。
    返回 (threads, state); state: {'done':Event, 'stop':Event, 'evt':Event}。"""
    evt = threading.Event()
    state = {"done": threading.Event(), "stop": threading.Event(), "evt": evt}
    lock = threading.Lock()
    cnt = [0]

    def _worker():
        while not state["stop"].is_set():
            try:
                item = rawq.get(timeout=1)
            except Exception:
                continue
            if state["stop"].is_set():
                return
            if item[0] == "END":
                with lock:
                    cnt[0] += 1
                    last = (cnt[0] == n_rp)
                if last:
                    _qput_stop(detq, PREP_END, state["stop"], evt, bounded=False)
                    state["done"].set()
                state["done"].wait()
                return
            if item[0] == "ERR":
                # 坏页占位 → 空页 6 元组(与 det_prep 一致), 防 gpu_exec unpack 崩溃
                _qput_stop(detq, (item[1], None, None, None, 1.0, 1.0), state["stop"], evt)
                continue
            i, arr = item
            if arr is None:
                _qput_stop(detq, (i, None, None, None, 1.0, 1.0), state["stop"], evt)
                continue
            try:
                x, shape = eng.det_preprocess(arr)
                H, W = x.shape[2], x.shape[3]
                # 2026-09-08 coordfix: 补零到 960 后 DBPostProcess 按画布回缩坐标,
                # 横向被压 W/960 → 记 fx,fy=960/内容尺寸 供 _det_post 乘回
                # 2026-09-10 V6_DET_BUCKET=1: 改为 32 对齐桶补零(避免白算)
                ph, pw = _det_pad_shape(H, W)
                fx, fy = pw / W, ph / H
                if H == ph and W == pw:
                    xp = x
                else:
                    xp = np.zeros((1, 3, ph, pw), dtype=np.float32)
                    xp[:, :, :H, :W] = x
                _qput_stop(detq, (i, arr, xp, shape, fx, fy), state["stop"], evt)
            except Exception as e:
                log.error(f"crew_prep i={i}: {e}")
                _qput_stop(detq, (i, None, None, None, 1.0, 1.0), state["stop"], evt)

    threads = [threading.Thread(target=_worker, daemon=True,
                                name=f"crew_prep_{k}")
               for k in range(CPU_STAGE_THREADS)]
    for t in threads:
        t.start()
    return threads, state


def _run_book(eng, path, ancient, bid, result_q, in_stream=None, next_job=None):
    """单书流水线。

    in_stream=None: 模式 A, 现场 spawn 8 渲染进程 + entry + det_prep 池。
    in_stream=(rawq, detq, errq, procs, crew_threads, prep_state, mem): 模式 C,
      上一本尾段预渲染+预处理好的流(crew 已把本书全部页 det_preprocess 进 detq,
      128 页缓冲紧贴 GPU det) → 直接消费 detq, 不再现场 spawn/预处理。
    next_job=(bid,path,ext,ancient): 本书渲染/预处理完成且剩余在途页 ≤
      PRERENDER_TAIL 时, 为主线程现场 spawn 下一本: 渲染进程 + prep crew,
      返回同样 7 元流 → 消除书间 GPU 空窗。
    返回 (rawq, detq, errq, procs, crew_threads, prep_state, mem) 或 None.
    """
    ctx = mp.get_context("spawn")
    scale = 3.0 if ancient else 2.0
    # 2026-09-04 14:27: 8 渲染子进程各渲 1/8 页。实测 16 进程 spawn 开销大
    # (同书 111s vs 4进程 82s, 每本 spawn 16 个进程 ~15-20s 成本) → 回调 8。
    # 渲染 8 + crop池 8 + OMP 8 → 各 CPU 阶段分散 8 核, 总不超 16。
    n_rp = 8
    mode_c = in_stream is not None
    crew_threads = []
    prep_state = None
    if mode_c:
        # 预渲染+预处理流: 上一本尾段已 spawn/处理, 直接消费 detq
        bufq, detq, errq, rps, crew_threads, prep_state, mem = in_stream
        log.info(f"[prerender] book {bid} 消费预渲染+预处理流(直达 GPU det 前)")
        try:
            if V6_RENDER_POOL:
                import render_pool as _rpool
                _rpool.get_pool(ctx, V6_RENDER_POOL_SIZE, V6_RENDER_POOL_WINDOW, log).set_current(bid)
        except Exception:
            pass
    else:
        _bs = _book_scale(_db_pages(bid))   # 2026-09-15: 首本也按书大小定队列
        mem = _mem_new(ctx)                 # 2026-09-17: 在途内存记账(字节级背压)
        bufq = ctx.Queue(maxsize=_qcap(160, _bs))
        errq = ctx.Queue()
        if V6_RENDER_POOL:
            # 历史事故: 常驻池（限并发）；真实页数由池子 probe 后回填
            import render_pool as _rpool
            _pool = _rpool.get_pool(ctx, V6_RENDER_POOL_SIZE, V6_RENDER_POOL_WINDOW, log)
            _pool.register(bid, bufq, errq, n_rp, path, scale, window=64)   # 历史事故: 当前书大窗口
            mem = _pool.mem          # 历史事故: 池级字节额度，下游 _det_post release 同一计数器
            _pool.start_book(bid)
            rps = []
            log.info(f"[prerender] book {bid} 提交常驻渲染池(池大小 {V6_RENDER_POOL_SIZE})")
        else:
            rps = _spawn_renderers(ctx, path, scale, n_rp, bufq, errq, mem)
            log.info(f"[prerender] book {bid} 现场 spawn 渲染({n_rp} proc)")
    npages = _read_npages(rps if not mode_c else None, errq)
    result_q.put(("n", bid, npages, ancient))

    # ---- 各阶段队列 (2026-09-11 重新标定; 2026-09-15 改为按书大小动态缩放) ----
    bk_scale = _book_scale(npages)
    log.info(f"[qscale] book {bid} npages={npages} → 队列×{bk_scale}")
    rendered_q = queue.Queue(maxsize=_qcap(128, bk_scale))   # (i, arr) 渲染中转队列
    if mode_c:
        det_in_q = detq            # 预渲染+预处理流: 缓冲直达 GPU det
        det_evt = prep_state["evt"]   # crew 每放一页置位
    else:
        det_in_q = queue.Queue(maxsize=_qcap(128, bk_scale))  # GPU det 前: 预处理链可屯页
        det_evt = threading.Event()          # 通知 gpu_exec: det_in_q 有新数据
    # 下游队列尽量放大, 让 gpu_exec 不被下游 CPU 消费慢而 put 阻塞 (GPU 饿死主因之一)
    det_out_q = queue.Queue(maxsize=_qcap(128, bk_scale))  # (i, arr, prob, shape)
    crop_q = queue.Queue(maxsize=_qcap(32, bk_scale))       # (i, crops)
    # rec 在途深度需 >= REC_MIN(5): rec_in_q 存 batch 输入, 容量够让 det 把 5+ 页推入 rec 管线
    rec_in_q = queue.Queue(maxsize=_qcap(48, bk_scale))     # (i, batch, n_real, last)
    # rec_out_q 存 logits(CPU 数组), 放大解耦 gpu_exec, 不受显存限制
    rec_out_q = queue.Queue(maxsize=16)    # (i, logits, n_real, last) (24→16)

    # ---- 2026-09-11 诊断(V6_QSTATS=1, 默认关): 队列深度/字节占用+在途页周期上报 ----
    if os.environ.get("V6_QSTATS") == "1":
        _qstat_qs = [("bufq", bufq), ("rendered_q", rendered_q), ("det_in_q", det_in_q),
                     ("det_out_q", det_out_q), ("crop_q", crop_q), ("rec_in_q", rec_in_q),
                     ("rec_out_q", rec_out_q)]

        def _nbytes(o, depth=0):
            if depth > 4 or o is None:
                return 0
            if hasattr(o, "nbytes"):
                try:
                    return int(o.nbytes)
                except Exception:
                    return 0
            if isinstance(o, (tuple, list)):
                return sum(_nbytes(x, depth + 1) for x in o)
            return 0

        def _qstats():
            while not stop_event.is_set():
                try:
                    parts = []
                    for nm, q in _qstat_qs:
                        try:
                            n = q.qsize()
                            items = list(getattr(q, "queue", []))[:12]
                            b = sum(_nbytes(it) for it in items)
                            ms = q.maxsize if getattr(q, "maxsize", 0) else "inf"
                            parts.append(f"{nm}={n}/{ms}({b/1e6:.0f}MB)")
                        except Exception:
                            parts.append(f"{nm}=ERR")
                    parts.append("inflight(detP=%s recP=%s pages=%s)" % (CD.get("detP"), CD.get("recP"), CD.get("recInFlight")))
                    log.info("[qstat] " + " ".join(parts))
                except Exception:
                    pass
                time.sleep(5)

        _qstats_factory = lambda: threading.Thread(target=_qstats, daemon=True, name="qstats").start()

    END = object()
    stop_event = threading.Event()
    if mode_c:
        rendered_done = prep_state["done"]  # crew 全页预处理完并已放 PREP_END
    else:
        rendered_done = threading.Event()    # 入口收齐 n_rp 个 END 置位
    done_pages = 0                      # 已完整解码并发结果的页数(单线程 rec_decode 写)
    CD = {"entry": 0, "prep": 0, "det": 0, "post": 0, "rp": 0}  # [diag] 各阶段页计数

    # ---- 2026-11-05 历史事故: 方案 B —— 宽度桶 rec 执行器（V6_REC_BUCKET=1 开启）----
    #   动机: 逐页组批的 pad 浪费大（稀疏书 53–69%），把同一宽度的 crop 跨页攒成批可省掉宽 padding。
    #   实测（干净 GPU，60 页 / 2,297 crop）：depth 24 下 4.26 页/s，逐页基线 2.34 = 1.82×。
    #   作用域: **只跨页、不跨书**（每本书独立执行器，书末 close 排空）——
    #   这样页面结账、缺页统计、checkpoint 语义全都不变，风险最小。
    BUCKET_MODE = os.environ.get("V6_REC_BUCKET", "0") in ("1", "true", "True")
    bkt = None
    bucket_done = threading.Event()
    if BUCKET_MODE:
        try:
            try:
                import rec_bucket_pipe as _rb
                bkt = _rb.PipelinedRecBucket(eng, logger=lambda m: log.info("[bucket] " + str(m)))
            except Exception as _e1:
                log.warning(f"[bucket] 三段流水版不可用({_e1!r}), 回落单线程版")
                import rec_bucket as _rb
                bkt = _rb.RecBucket(eng, logger=lambda m: log.info("[bucket] " + str(m)))
            log.info(f"[bucket] book {bid} 启用宽度桶 rec 执行器: depth={bkt.depth} prio={bkt.prio} "
                     f"pause={bkt.pause} bytes={int(bkt.max_bytes/1048576)}MB pages={bkt.max_pages}")
        except Exception as e:
            log.error(f"[bucket] 初始化失败, 回落逐页模式: {e!r}")
            bkt = None
            BUCKET_MODE = False

    def _bucket_emit():
        """把桶执行器完成的整页结果送进 result_q（与 rec_decode 的整页结果同格式）"""
        nonlocal done_pages
        while True:
            try:
                got = bkt.pop_completed()
            except Exception:
                got = []
            for key, text, conf in got:
                done_pages += 1
                try:
                    result_q.put(("r", bid, key[1], text, conf))
                except Exception:
                    pass
            if bucket_done.is_set() and not got:
                return
            time.sleep(0.01)

    if os.environ.get("V6_QSTATS") == "1":
        _qstats_factory()   # stop_event 已定义, 此处再启动(避免闭包提前访问)

    # ---- 2026-11-01 历史事故 修复①: 在途字节硬上限(按字节而不是按页数) ----
    #   背景: 10-30 15:21 内存 20 秒内 37→86 GB(book 81274 finalize 归档 690 页 与 下一本预渲染同时发生)。
    #   根因链条未完全证实, 但队列上限只按"页数"定, 大页书一叠加就没有字节意义上的天花板。
    #   做法: 每 2 s 统计各队列里 ndarray 的实际字节数, 超过 V6_INFLIGHT_BYTES_MB 就把各队列 maxsize 收 25%
    #   (只收紧, 不恢复; 下限 8)。默认 10000MB, 设 0 关闭。收缩会打印日志便于复盘。
    _INFLIGHT_MB = int(os.environ.get("V6_INFLIGHT_BYTES_MB", "10000") or 0)

    def _nb_of(o, depth=0):
        if depth > 4 or o is None:
            return 0
        if hasattr(o, "nbytes"):
            try:
                return int(o.nbytes)
            except Exception:
                return 0
        if isinstance(o, (tuple, list)):
            return sum(_nb_of(x, depth + 1) for x in o)
        return 0

    if _INFLIGHT_MB > 0:
        _guard_qs = [("bufq", bufq), ("rendered_q", rendered_q), ("det_in_q", det_in_q),
                     ("det_out_q", det_out_q), ("crop_q", crop_q), ("rec_in_q", rec_in_q)]

        def _inflight_guard():
            while not stop_event.is_set():
                try:
                    tot = 0
                    for _nm, _q in _guard_qs:
                        try:
                            _items = list(getattr(_q, "queue", []))[:96]
                        except Exception:
                            _items = []
                        tot += sum(_nb_of(it) for it in _items)
                    if tot > _INFLIGHT_MB * 1048576:
                        for _nm, _q in _guard_qs:
                            try:
                                if _q.maxsize and _q.maxsize > 8:
                                    _q.maxsize = max(8, int(_q.maxsize * 0.75))
                            except Exception:
                                pass
                        log.warning(f"[mem-guard] book {bid} 在途 {tot/1e9:.1f}GB > {_INFLIGHT_MB}MB → "
                                    f"队列上限收缩: " + " ".join(f"{nm}={q.maxsize}" for nm, q in _guard_qs))
                except Exception:
                    pass
                time.sleep(2)

        threading.Thread(target=_inflight_guard, daemon=True, name="memguard").start()

    # ---- 入口线程: 渲染流 → rendered_q ----
    # 2026-09-04: 8 渲染进程各发一个 END, 收齐 n_rp 个才结束。
    # 2026-09-06: 去掉 alive 检查(预渲染流模式下填充进程可能已退出而页还在队列),
    # 改为 120s 无消息停摆断开; 收齐 END 后置 rendered_done 供主线程触发下本预渲染。
    def _entry():
        end_count = 0
        stall = 0
        try:
            while not stop_event.is_set() and end_count < n_rp:
                try:
                    item = bufq.get(timeout=5)
                except Exception:
                    stall += 5
                    if stall >= 120:
                        log.error(f"book {bid} 渲染流停摆 120s (END {end_count}/{n_rp}) -> 断开")
                        break
                    continue
                stall = 0
                if item[0] == "END":
                    end_count += 1
                    continue
                if item[0] == "ERR":
                    rendered_q.put((item[1], None))
                    CD["entry"] += 1
                    continue
                rendered_q.put(item)
                CD["entry"] += 1
            if end_count >= n_rp:
                rendered_done.set()
        finally:
            # 8 个 det_prep worker 各收一个 END
            try:
                for _ in range(CPU_STAGE_THREADS):
                    rendered_q.put(END)
            except Exception:
                pass

    # ---- 阶段 A: det_preprocess (CPU 8 线程池) ----
    # det 输入 pad 到固定 [1,3,960,960]; 保留原 shape 供 DBPostProcess 缩放。
    # 2026-09-06: 单线程 → 8 线程池(cv2 resize/normalize 释放 GIL, 页序由下游按 i 归位)。
    # END 收尾: 上游发 CPU_STAGE_THREADS 个 END, 每 worker 收一个后等待全部收齐
    # (此时无在途页) 再由最后一人向下游发单个 END。
    det_evt = threading.Event()  # 通知 gpu_exec: det_in_q 有新数据(消除轮询空等)
    det_prep_state = {"cnt": 0}
    det_prep_lock = threading.Lock()
    det_prep_done = threading.Event()
    def _det_prep():
        try:
            while True:
                item = rendered_q.get()
                if item is END:
                    with det_prep_lock:
                        det_prep_state["cnt"] += 1
                        last = (det_prep_state["cnt"] == CPU_STAGE_THREADS)
                    if last:
                        try:
                            det_in_q.put(END)
                            det_evt.set()
                        except Exception:
                            pass
                        det_prep_done.set()
                    # 2026-10-01: 有界等待。原来是无超时的 wait() —— 只要有 1 个同伴线程
                    # 因异常提前退出(没领到自己的 END), 这里就永久挂死, 整本 3.8h 的成果
                    # 被 os._exit 丢弃(book 12067 实测 5 轮 / 19.7h)。改为超时后强制退出,
                    # 让线程数归零 → 本书走正常返回路径 → 至少能把已算好的页落库。
                    if not det_prep_done.wait(timeout=WAIT_END_S):
                        log.error(f"book {bid} det_prep 等待同伴收尾超时 "
                                  f"{WAIT_END_S}s({det_prep_state['cnt']}/{CPU_STAGE_THREADS}) → 强制退出该线程")
                    return
                i, arr = item
                CD["prep"] += 1
                if arr is None:
                    det_in_q.put((i, None, None, None, 1.0, 1.0))
                    det_evt.set()
                    continue
                try:
                    x, shape = eng.det_preprocess(arr)
                    H, W = x.shape[2], x.shape[3]
                    # 2026-09-08 coordfix: 同上 crew, 记录 fx,fy
                    # 2026-09-10 V6_DET_BUCKET=1: 32 对齐桶补零
                    ph, pw = _det_pad_shape(H, W)
                    fx, fy = pw / W, ph / H
                    if H == ph and W == pw:
                        xp = x
                    else:
                        xp = np.zeros((1, 3, ph, pw), dtype=np.float32)
                        xp[:, :, :H, :W] = x
                    det_in_q.put((i, arr, xp, shape, fx, fy))
                    det_evt.set()
                except Exception as e:
                    log.error(f"det_prep i={i}: {e}")
                    det_in_q.put((i, None, None, None, 1.0, 1.0))
                    det_evt.set()
        except Exception as e:
            log.error(f"det_prep worker 异常: {e}")
            with det_prep_lock:
                det_prep_state["cnt"] += 1
                last = (det_prep_state["cnt"] == CPU_STAGE_THREADS)
            if last:
                try:
                    det_in_q.put(END)
                    det_evt.set()
                except Exception:
                    pass
                det_prep_done.set()
            if not det_prep_done.wait(timeout=WAIT_END_S):
                log.error(f"book {bid} det_prep 异常分支等待同伴超时 {WAIT_END_S}s → 强制退出")

    # ---- 阶段 B: det_postprocess + crop (CPU 1 线程) ----
    def _det_post():
        try:
            while True:
                item = det_out_q.get()
                if item is END:
                    break
                i, arr, prob, shape, fx, fy = item
                CD["post"] += 1
                if prob is None:
                    _mem_release(mem, int(arr.nbytes) if arr is not None else 0)
                    crop_q.put((i, None))
                    continue
                try:
                    boxes = eng.det_postprocess(prob, shape)
                    if len(boxes) == 0:
                        crop_q.put((i, []))
                    else:
                        boxes = np.asarray(boxes, dtype=np.float64)
                        # 2026-09-08 coordfix: 补零回缩放误差 → 乘回 960/内容尺寸
                        if fx != 1.0 or fy != 1.0:
                            boxes[:, :, 0] *= fx
                            boxes[:, :, 1] *= fy
                        # 2026-09-08: det 框序自底向上/任意, 按 (y,x) 排序恢复阅读序
                        if len(boxes) > 1:
                            boxes = boxes[np.lexsort((boxes[:, :, 0].mean(1),
                                                      boxes[:, :, 1].mean(1)))]
                        # 并行裁剪(2026-09-03/04): cv2 释放 GIL, 常驻线程池 8 线程吃多核,
                        # 消除 det_post 单核满载导致的 GPU 空等。2+ 框即并行。
                        if len(boxes) >= CROP_MIN_BOXES:
                            crops = eng.crop_boxes_par(arr, boxes)
                        else:
                            crops = eng.crop_boxes(arr, boxes)
                        # 2026-09-17 B策略: 回传该页文字框(归一化到页面), 供"页内插图"判定
                        try:
                            _ah = max(1, arr.shape[0]); _aw = max(1, arr.shape[1])
                            result_q.put(("bx", bid, i,
                                          [[[float(p[0]) / _aw, float(p[1]) / _ah] for p in q]
                                           for q in boxes]))
                        except Exception:
                            pass
                        crop_q.put((i, crops))
                except Exception as e:
                    log.error(f"det_post i={i}: {e}")
                    crop_q.put((i, None))
                finally:
                    # 2026-09-17: 裁完即弃原图 → 归还在途内存额度
                    _mem_release(mem, int(arr.nbytes) if arr is not None else 0)
        finally:
            # 8 个 rec_prep worker 各收一个 END
            try:
                for _ in range(CPU_STAGE_THREADS):
                    crop_q.put(END)
            except Exception:
                pass

    # ---- 阶段 C: rec_preprocess (CPU 8 线程池) ----
    # 每页 crops 切成 ≤24 块的多批, 宽度按批内最大块动态 pad(32倍数) → 与预热宽度桶匹配。
    # 2026-09-06: 单线程 → 8 线程池(numpy 释放 GIL); END 收尾同 det_prep。
    rec_evt = threading.Event()  # 通知 gpu_exec: rec_in_q 有新数据
    rec_prep_state = {"cnt": 0}
    rec_prep_lock = threading.Lock()
    rec_prep_done = threading.Event()
    def _rec_prep():
        nonlocal done_pages
        try:
            while True:
                item = crop_q.get()
                if item is END:
                    with rec_prep_lock:
                        rec_prep_state["cnt"] += 1
                        last = (rec_prep_state["cnt"] == CPU_STAGE_THREADS)
                    if last:
                        if BUCKET_MODE and bkt is not None:
                            # 书末排空宽度桶：把最后几个小桶也算完，再放 END 沿链下传
                            try:
                                for _key, _text, _conf in bkt.close():
                                    done_pages += 1
                                    try:
                                        result_q.put(("r", bid, _key[1], _text, _conf))
                                    except Exception:
                                        pass
                                st = dict(bkt.stats)
                                log.info(f"[bucket] book {bid} 排空完成: 批={st['batches']} "
                                         f"行={st['rows']} 强制={st['forced']} 桶峰={st['max_bucket']} "
                                         f"延迟峰={st['delay_pages_max']}页/{st['delay_sec_max']:.1f}s")
                            except Exception as _e:
                                log.error(f"[bucket] book {bid} 排空异常: {_e!r}")
                            bucket_done.set()
                        try:
                            rec_in_q.put(END)
                            rec_evt.set()
                        except Exception:
                            pass
                        rec_prep_done.set()
                    if not rec_prep_done.wait(timeout=WAIT_END_S):
                        log.error(f"book {bid} rec_prep 等待同伴收尾超时 "
                                  f"{WAIT_END_S}s → 强制退出该线程")
                    return
                i, crops = item
                if BUCKET_MODE and bkt is not None:
                    # 方案 B: 把整页 crop 交给宽度桶执行器（跨页组批），结果由 _bucket_emit 送回
                    try:
                        if not crops:
                            CD["rp"] += 1
                            result_q.put(("r", bid, i, "", 0.0))
                        else:
                            bkt.submit_page((bid, i), list(enumerate(crops)))
                            CD["rp"] += 1
                    except Exception as e:
                        log.error(f"bucket submit i={i}: {e!r}")
                        CD["rp"] += 1
                        result_q.put(("r", bid, i, "", 0.0))
                    continue
                if crops is None or (isinstance(crops, list) and len(crops) == 0):
                    rec_in_q.put((i, None, 0, True, None))
                    rec_evt.set()
                    CD["rp"] += 1
                    continue
                try:
                    # 2026-11-05 方案 A: 批内按宽度降序（只改"哪几行拼一批"，解码后按 pos 还原阅读序）
                    if REC_SORT and len(crops) > 1:
                        order = sorted(range(len(crops)), key=lambda k: -crops[k].shape[1])
                        seq_crops = [crops[k] for k in order]
                    else:
                        order = None
                        seq_crops = crops
                    chunks = eng.rec_preprocess_chunked(seq_crops)
                    off = 0
                    for k, (batch, n_real, cur_w) in enumerate(chunks):
                        last_b = (k == len(chunks) - 1)
                        pos = order[off:off + int(n_real)] if order is not None else None
                        off += int(n_real)
                        rec_in_q.put((i, batch, n_real, last_b, pos))
                        rec_evt.set()
                        if last_b:
                            CD["rp"] += 1
                except Exception as e:
                    log.error(f"rec_prep i={i}: {e}")
                    rec_in_q.put((i, None, 0, True, None))
                    rec_evt.set()
        except Exception as e:
            log.error(f"rec_prep worker 异常: {e}")
            with rec_prep_lock:
                rec_prep_state["cnt"] += 1
                last = (rec_prep_state["cnt"] == CPU_STAGE_THREADS)
            if last:
                try:
                    rec_in_q.put(END)
                    rec_evt.set()
                except Exception:
                    pass
                rec_prep_done.set()
            if not rec_prep_done.wait(timeout=WAIT_END_S):
                log.error(f"book {bid} rec_prep 异常分支等待同伴超时 {WAIT_END_S}s → 强制退出")

    # ---- 阶段 D: rec_decode (CPU 1 线程) ----
    # 每页可能多批; 按页聚合, 最后一批(last=True)时发一个整页结果
    def _rec_decode():
        nonlocal done_pages
        page_acc = {}  # i -> [texts, confs]
        try:
            while True:
                item = rec_out_q.get()
                if item is END:
                    break
                if len(item) == 5:
                    i, logits, n_real, last, pos = item
                else:
                    i, logits, n_real, last = item
                    pos = None
                if logits is None:
                    if last:
                        done_pages += 1
                        result_q.put(("r", bid, i, "", 0.0))
                        page_acc.pop(i, None)
                    continue
                try:
                    texts, confs = eng.rec_decode(logits, n_real)
                    acc = page_acc.setdefault(i, [[], [], []])
                    acc[0].extend(texts)
                    acc[1].extend(confs)
                    if pos is not None:
                        acc[2].extend(pos)
                    if last:
                        all_t = acc[0]
                        all_c = acc[1]
                        # 方案 A: 排序过的批按 pos 还原阅读序（未排序时 acc[2] 为空，行为不变）
                        if acc[2] and len(acc[2]) == len(all_t):
                            _ord = sorted(range(len(all_t)), key=lambda k: acc[2][k])
                            all_t = [all_t[k] for k in _ord]
                            all_c = [all_c[k] for k in _ord]
                        text = "\n".join(all_t)
                        conf = sum(all_c) / len(all_c) if all_c else 0.0
                        done_pages += 1
                        result_q.put(("r", bid, i, text, conf))
                        page_acc.pop(i, None)
                except Exception as e:
                    log.error(f"rec_decode i={i}: {e}")
                    if last:
                        done_pages += 1
                        result_q.put(("r", bid, i, "", 0.0))
                        page_acc.pop(i, None)
        finally:
            try:
                result_q.put(("r", bid, -1, "", 0.0))  # 书结束哨兵
            except Exception:
                pass

    def _try_gpu(desc, i, fn, put_ok, put_fail):
        try:
            r = fn()
            put_ok(r)
            return True
        except Exception as e:
            log.error(f"{desc} i={i}: {e}")
            put_fail()
            return False

    # ---- GPU 执行器 (1 线程) ----
    # 调度策略: det 始终优先 (把页推向 rec 管线), 维持 rec 在途页数 >= REC_MIN(5);
    # 只有当 rec 在途 >= 5 或没有 det 可做时, 才执行 rec 推理清空队列。
    # rec 在途 = 已从 rec_in_q 取出、正待/正在 rec 推理的 页集合(按页去重)。
    REC_MIN = 5

    def _gpu_exec():
        det_pending = {}      # i -> (arr, xp, shape)
        rec_pending = {}      # (i, seq) -> (batch, n_real, last)
        rec_seq = {}          # i -> 下一页内批次序号(单调递增, 防键重名)
        rec_inflight_pages = set()  # 已在 GPU 排队/推理中的页 i
        det_exhausted = False
        rec_exhausted = False
        det_end_sent = False
        rec_end_sent = False

        # 2026-09-03 23:45 死锁修复: 下游队列满时 gpu_exec 曾阻塞在 put,
        # 无法回头消费 rec_in_q → rec 管线停 → 下游更慢 → 队列更满 → 永久死锁。
        # 改为: 所有下游输出先 put_nowait, 满则暂存本地缓冲, 主循环顶部先 flush。
        # gpu_exec 永不因 det 输出阻塞, 能持续交替消费 det/rec 两条输入。
        det_out_buf = []   # 待写入 det_out_q 的结果/END
        rec_out_buf = []   # 待写入 rec_out_q 的结果/END

        def _qput(q, item, buf):
            """非阻塞入队, 满则暂存本地缓冲。"""
            try:
                q.put_nowait(item)
                return True
            except Exception:
                buf.append(item)
                return False

        def _flush_buf(q, buf):
            """把本地缓冲尽量排入队列(非阻塞); 返回是否还剩残留。"""
            while buf:
                try:
                    q.put_nowait(buf[0])
                    buf.pop(0)
                except Exception:
                    return True
            return False

        # GPU 线程单入口唤醒事件: det_evt/rec_evt 由上游 CPU 线程 set。
        # 只要任一队列有新数据就立刻醒, 消除 3ms 轮询空等 → GPU 持续交替不空转。
        def _fill():
            nonlocal det_exhausted, rec_exhausted
            got = False
            while len(det_pending) < DET_PENDING_MAX:
                try:
                    item = det_in_q.get_nowait()
                except Exception:
                    break
                got = True
                if item is END or item is PREP_END:  # 模式 C: 预渲染 crew 用 PREP_END
                    det_exhausted = True
                    continue
                i, arr, xp, shape, fx, fy = item
                if xp is None:
                    _qput(det_out_q, (i, None, None, None, 1.0, 1.0), det_out_buf)
                else:
                    det_pending[i] = (arr, xp, shape, fx, fy)
            # 2026-11-09 历史事故: 这条兜底默认**关闭**。
            #   事故: 86105/86225 两本连续在书末丢 **1 页**、流水线线程不退出、被 salvage 短交。
            #   机理怀疑: crew 置 done 与最后一页进 det_in_q 之间存在竞态，此处"队列空即判结束"
            #   会在最后一页仍在飞时提前收流 ⇒ 少 1 页。f 已回滚 bounded=True→False（哨兵不再被丢），
            #   本兜底也就没必要。需要时用 V6_PREP_END_FALLBACK=1 显式打开。
            if (os.environ.get("V6_PREP_END_FALLBACK", "0") == "1"
                    and (not det_exhausted) and rendered_done.is_set() and det_in_q.empty()):
                det_exhausted = True
                try:
                    log.warning("[qput_stop] det 输入未见 PREP_END，但 crew 已完成且队列已空 → 按流结束处理")
                except Exception:
                    pass
            if got:
                det_evt.clear()
            got = False
            while len(rec_pending) < REC_PENDING_MAX:
                try:
                    item = rec_in_q.get_nowait()
                except Exception:
                    break
                got = True
                if item is END:
                    rec_exhausted = True
                    continue
                if len(item) == 5:
                    i, batch, n_real, last, pos = item
                else:
                    i, batch, n_real, last = item
                    pos = None
                if batch is None:
                    _qput(rec_out_q, (i, None, 0, last, pos), rec_out_buf)
                else:
                    # 2026-09-17 修复丢批竞态: 旧代码 seq = 当前在途条目数(位置计数) ——
                    # 当同页 (i,0) 已被弹出推理而其后继还在 rec_pending 时, 新批次的
                    # seq 会与在途键重名 → dict 赋值直接覆盖 → 该批整段文本(≤24 行)
                    # 被静默丢弃。实测 9515(325 页) 中 274/281/284 各丢 24/24/72 行,
                    # 且随内存/时序变化 → 稠密页(>24 框)全库性数据丢失。
                    # 改为每页单调递增序号, 键永不重名。
                    if LEGACY_REC_SEQ:      # 诊断开关: 旧的位置计数 seq(丢批 bug), 仅 A/B 用
                        seq = len([k for k in rec_pending if k[0] == i])
                    else:
                        seq = rec_seq.get(i, 0)
                        rec_seq[i] = seq + 1
                    rec_pending[(i, seq)] = (batch, n_real, last, pos)
                    rec_inflight_pages.add(i)
            if got:
                rec_evt.clear()

        def _do_det():
            """做一次 det 推理, 推一页进入 rec 管线。"""
            CD["det"] += 1
            i = min(det_pending.keys())
            arr, xp, shape, fx, fy = det_pending.pop(i)
            def _ok(p):
                _qput(det_out_q, (i, arr, p, shape, fx, fy), det_out_buf)
            def _fail():
                _qput(det_out_q, (i, None, None, None), det_out_buf)
            return _try_gpu("det_infer", i, lambda: eng.det_infer(xp), _ok, _fail)

        def _do_rec():
            """做一次 rec 推理 (最早进入的批次)。"""
            k = min(rec_pending.keys(), key=lambda t: (t[0], t[1]))
            page_i, seq = k
            batch, n_real, last, pos = rec_pending.pop(k)
            def _deliver(lg):
                _qput(rec_out_q, (page_i, lg, n_real, last, pos), rec_out_buf)
            def _fail():
                _qput(rec_out_q, (page_i, None, 0, last, pos), rec_out_buf)
            ran = _try_gpu("rec_infer", page_i, lambda: eng.rec_infer(batch, n_real),
                           _deliver, _fail)
            remaining = [k2 for k2 in rec_pending if k2[0] == page_i]
            if not remaining:
                rec_inflight_pages.discard(page_i)
            return ran

        try:
            last_op = None  # 'det' | 'rec'
            while not (det_end_sent and rec_end_sent):
                # 先把本地缓冲排入下游队列(非阻塞), 再取新活
                _flush_buf(det_out_q, det_out_buf)
                _flush_buf(rec_out_q, rec_out_buf)
                _fill()
                # 2026-09-11 诊断: 暴露 GPU 在途页数(供 [qstat])
                CD["detP"] = len(det_pending)
                CD["recP"] = len(rec_pending)
                CD["recInFlight"] = len(rec_inflight_pages)
                ran = False
                n_inflight = len(rec_inflight_pages)
                can_det = bool(det_pending)
                can_rec = bool(rec_pending)
                if can_det and (not can_rec or n_inflight < REC_MIN):
                    # rec 深度不足(或 rec 暂无) → 必须优先 det 喂 rec
                    ran = _do_det()
                    last_op = 'det'
                elif can_rec:
                    # 有 rec 可做: 若上一次是 rec 且 det 也有活, 交错过一次 det,
                    # 避免长 rec 突刺后 det 停摆/相位切换 GPU 空等; 否则做 rec。
                    if last_op == 'rec' and can_det:
                        ran = _do_det()
                        last_op = 'det'
                    else:
                        ran = _do_rec()
                        last_op = 'rec'
                elif can_det:
                    # rec 已排空但仍有 det(收尾时 rec_prep 跟不上): 继续 det
                    ran = _do_det()
                    last_op = 'det'

                # END 独立向下游传播 (避免环形等待); 非阻塞+缓冲, 队列满也不阻塞
                if det_exhausted and not det_pending and not det_end_sent:
                    det_end_sent = True
                    _qput(det_out_q, END, det_out_buf)
                if rec_exhausted and not rec_pending and not rec_end_sent:
                    rec_end_sent = True
                    _qput(rec_out_q, END, rec_out_buf)

                # 收尾: 本地缓冲有 END 残留时必须等它真正入队, 否则下游线程收不到
                if (det_end_sent and det_out_buf) or (rec_end_sent and rec_out_buf):
                    _flush_buf(det_out_q, det_out_buf)
                    _flush_buf(rec_out_q, rec_out_buf)
                    if det_out_buf or rec_out_buf:
                        # 下游队列仍满(理论上 det_post/rec_decode 在消费中会腾位),
                        # 短暂等待后重试, 避免自旋
                        time.sleep(0.01)
                        continue

                if not ran:
                    # 本轮无可做活: 阻塞等待上游任一队列有新数据,
                    # 或一切已结束。消除 3ms 轮询空等 (GPU 空转主因)。
                    if not (det_evt.is_set() or rec_evt.is_set()):
                        det_evt.wait(timeout=0.05)
        finally:
            stop_event.set()

    # ---- 启动线程 ----
    # 模式 A: entry + det_prep×8; 模式 C: 采用 gate 处已启动的预渲染 crew(8 线程)
    threads = []
    if mode_c:
        threads.extend(crew_threads)
    else:
        t = threading.Thread(target=_entry, daemon=True, name="entry")
        t.start()
        threads.append(t)
        for k in range(CPU_STAGE_THREADS):
            t = threading.Thread(target=_det_prep, daemon=True,
                                 name=f"det_prep_{k}")
            t.start()
            threads.append(t)
    for fn, name in [
        (_det_post, "det_post"),
        (_rec_prep, "rec_prep"),
        (_rec_decode, "rec_decode"),
        (_gpu_exec, "gpu_exec"),
    ]:
        nw = CPU_STAGE_THREADS if name == "rec_prep" else 1
        for k in range(nw):
            tname = name if nw == 1 else f"{name}_{k}"
            t = threading.Thread(target=fn, daemon=True, name=tname)
            t.start()
            threads.append(t)
    if BUCKET_MODE and bkt is not None:
        t = threading.Thread(target=_bucket_emit, daemon=True, name="bucket_emit")
        t.start()
        threads.append(t)

    # ---- 主线程: 等线程退出期间, 在本书尾巴处触发下一本预渲染+预处理 ----
    out_stream = [None]
    spawned_next = [False]
    # 2026-09-14: 书级超时改自适应 —— 大部头高密度书(如数学辞海 1042 页, ~1页/s)会在 900s 硬超时被误杀
    # (表现为 "流水线线程未退出 -> 进程自杀" + 书记 failed="处理进程中断")。
    # 规则: max(900s, 2.5s/页 + 300s)，给最慢书留足余量。
    _book_deadline_s = max(900, int(2.5 * npages) + 300)
    # 2026-10-04 再修正(重要): 上面的 2.5 s/页 对**词典页**根本不够 —— 辞海族实测
    # 0.22~0.39 页/s(2.6~4.5 s/页, 每页 ~180 个文字框)。后果是"健康书被墙钟截断":
    #   book 43314(5892 页): 期限 15030s, 第 15031s 停下, 实收 5855/5892(缺 37 页)
    #     → 落库 salvaged_short_37, 必须人工补页(而它当时仍在以 0.40 页/s 正常出页);
    #   book 43307(706 页): 期限只有 2065s, 而它 0.22 页/s 需要 3209s
    #     → 会在 ~65% 处被截断, 缺 ~246 页。
    # 关键认识: "真卡死"现在已由 stall-break(90s 无进展即向各队列注 END 放通)负责, 所以
    # 墙钟期限降级为**兜底**: 只要还在出页就不断续期(V6_DEADLINE_RESUME_S, 默认 600s),
    # 只有"连续 600s 毫无进展"(说明连 END 注入都放不通)才强制结账 —— 慢书自然跑完,
    # 卡死书依然封顶。同时保留一条**绝对上限**(约 3 倍实测最慢), 防止"每 599s 出一页"
    # 这种病态书无限续期。
    _DEADLINE_RESUME_S = float(os.environ.get("V6_DEADLINE_RESUME_S", "600") or 600)
    _book_hard_deadline_s = max(900, int(8.0 * npages) + 1800)
    t_deadline = time.time() + _book_deadline_s
    t_hard_deadline = time.time() + _book_hard_deadline_s

    def _maybe_prerender_next():
        """本书渲染/预处理完成(rendered_done)且剩余在途页 ≤ PRERENDER_TAIL →
        spawn 下一本: 8 渲染进程 + prep crew(8 线程 det_preprocess), 输出到
        128 页 detq(紧贴下一本 GPU det 输入)。spawn 阻塞在主线程(~10-15s),
        期间流水线线程继续消化剩余页, GPU 不空。"""
        if next_job is None or spawned_next[0]:
            return
        # 2026-11-09 历史事故: 不再要求"本书渲染完成"才允许预渲染下一本。
        #   证据: 提到 8 页/s 后，渲染几乎变成"刚够"——rendered_done 要等到只剩
        #   ~130 页才置位（日志: "剩≈132页≤400 -> 预渲染下本"），于是下一本只能
        #   提前 ~16 s 启动 ⇒ 切书仍有 10–20 s 空窗（40 分钟窗口里 55 次、185 s、7.6%）。
        #   8 个渲染进程只占 CPU（64 线程、实际只用 1.8 核），提前开没有资源问题。
        #   若 V6_PRERENDER_IGNORE_RENDERED_DONE=0 则恢复旧行为（保留回滚开关）。
        if os.environ.get("V6_PRERENDER_IGNORE_RENDERED_DONE", "1") != "1":
            if not rendered_done.is_set():
                return
        remain = npages - done_pages
        if remain > PRERENDER_TAIL:
            return
        nbid, npath, _ext, nancient = next_job
        nsc = _book_scale(_db_pages(nbid))   # 2026-09-15: 下一本也按书大小定队列
        nbq = ctx.Queue(maxsize=_qcap(160, nsc))
        neq = ctx.Queue()
        nscale = 3.0 if nancient else 2.0
        if V6_RENDER_POOL:
            import render_pool as _rpool
            _pool = _rpool.get_pool(ctx, V6_RENDER_POOL_SIZE, V6_RENDER_POOL_WINDOW, log)
            _pool.register(nbid, nbq, neq, n_rp, npath, nscale, window=8)  # 历史事故: 下一本只铺开头几页
            _pool.start_book(nbid)
            nprocs = []
        else:
            nprocs = _spawn_renderers(ctx, npath, nscale, n_rp, nbq, neq, mem)
        ndetq = queue.Queue(maxsize=_qcap(128, nsc))    # 紧贴下一本 GPU det 的预渲染缓冲
        nthreads, nstate = _make_prep_crew(eng, nbq, n_rp, ndetq)
        out_stream[0] = (nbq, ndetq, neq, nprocs, nthreads, nstate, mem)
        spawned_next[0] = True
        log.info(f"[prerender] book {bid} 渲染/预处理完, 剩≈{remain}页≤{PRERENDER_TAIL} "
                 f"-> 预渲染+预处理下本 {nbid} (渲染{n_rp}+crew{CPU_STAGE_THREADS})")

    # ================= 2026-10-03 卡死破除 (end-chain breaker) =================
    # 书末收尾是一条**阻塞队列链**:
    #   entry → rendered_q → det_prep(×8) → det_in_q → gpu_exec(det) → det_out_q
    #        → det_post → crop_q → rec_prep(×8) → rec_in_q → gpu_exec(rec)
    #        → rec_out_q → rec_decode
    # END 哨兵沿链逐段传递, 而 det_prep/rec_prep 还要"数满 CPU_STAGE_THREADS 个 END"
    # 的**计数屏障**才向下游转发。所以链上**任意一环的消费者卡住**, 下游就永远收不到
    # END → 主线程只能空等到书级 deadline(max(900, 2.5×页+300)≈2315s) 再 salvage。
    # 实测(43306/43308, 辞海第六版插图本): 停在 ~69% 处, 缺口 31% > 2% 阈值 →
    # 判失败重排 → **整本 553 页成果全丢**, 而且重跑必然复现(实测各失败 4 次)。
    # 对策: 监控"进度是否停滞"; 停滞超过 V6_STALL_BREAK_S(默认 90s) 就向**每个阶段队列**
    # 各投一个 END, 让每个阻塞中的消费者都能醒来看见 END 并干净退出 → 整条链被放通,
    # 本书按实收页数走正常结账路径。卡住的线程不强杀(它是 daemon; 结账后
    # _set_abort_worker 会让整个 worker 退出、由父进程重启), 所以不污染后续的书。
    def _inject_end_all():
        # 2026-10-30 历史事故: 返回每个队列的注入结果 —— 队列满时 put_nowait 抛 Full,
        # 旧代码把异常吞掉, 于是"注入了 END"其实一个都没进, 下游已退出/prep 卡在 put
        # 上就变成永久死锁(book 87191: 8 个 crew_prep 阻塞 0% CPU, GPU 空转 7 分钟)。
        _st = []
        for _nm, _q, _evt in (("rendered", rendered_q, None), ("det_in", det_in_q, det_evt),
                              ("det_out", det_out_q, None), ("crop", crop_q, None),
                              ("rec_in", rec_in_q, rec_evt), ("rec_out", rec_out_q, None)):
            try:
                _q.put_nowait(END)
                _st.append(_nm + ":ok")
            except Exception as _e:
                _st.append("{0}:FAIL({1})".format(_nm, type(_e).__name__))
            if _evt is not None:
                try:
                    _evt.set()
                except Exception:
                    pass
        return " ".join(_st)

    _stall_s = float(os.environ.get("V6_STALL_BREAK_S", "90") or 90)
    _sb_n = 0
    _prog = [time.time(), (done_pages, sum(CD.values()))]
    try:
        while any(t.is_alive() for t in threads):
            _maybe_prerender_next()
            _cur = (done_pages, sum(CD.values()))
            if _cur != _prog[1]:
                _prog = [time.time(), _cur]
                # 有进展 → 墙钟期限续期(上限受 t_hard_deadline 约束)。见上面 2026-10-04 注释:
                # 期限只用来兜底"连 END 注入都放不通", 不能拿来截断仍在正常出页的慢书。
                t_deadline = min(max(t_deadline, time.time() + _DEADLINE_RESUME_S),
                                 t_hard_deadline)
            elif (time.time() - _prog[0]) > _stall_s:
                _sb_n += 1
                _inj = _inject_end_all()
                log.error(f"[stall-break] book {bid} 流水线停滞 {_stall_s:.0f}s "
                          f"(done={done_pages}/{npages} 阶段计数={_cur[1]}) 存活="
                          f"{[t.name for t in threads if t.is_alive()]} → 向各阶段队列注入 END 放通收尾链"
                          f" 第{_sb_n}次 | 注入结果: {_inj}")
                if _sb_n >= 2:
                    # 2026-10-30 历史事故: 第一次注入后仍无进展 = 放通链已断(典型: 队列满 → END 没进去,
                    # 下游线程已退出 → prep 永久阻塞在 put 上)。继续每 90s 注入只会让 GPU 空转,
                    # 所以第二次仍无效就硬退出, 交给 supervisor 回收重启(启动时的 [ckpt] 断点清理
                    # 会丢弃半本书并重新入队, 不会丢书)。
                    log.error(f"[stall-break] book {bid} 第2次注入后仍无进展 → 硬退出(exit 75), "
                              f"交 supervisor 回收; 本进程内不再尝试放通")
                    try:
                        sys.stdout.flush()
                        sys.stderr.flush()
                    except Exception:
                        pass
                    os._exit(75)
                _prog = [time.time(), _cur]      # 限频: 再等一个窗口才重复注入
            time.sleep(0.2)
            if time.time() > t_deadline:
                # 2026-10-04: 必须留下明确日志 —— 43314 那次截断当时**没有任何 deadline 日志**,
                # 只能靠"完成耗时 15031s ≈ 期限 15030s"反推, 排查成本很高。
                log.error(f"[deadline] book {bid} 触及书级期限(实收 {done_pages}/{npages}, "
                          f"硬上限={'是' if time.time() > t_hard_deadline else '否'}, "
                          f"初始期限 {_book_deadline_s}s, 续期粒度 {_DEADLINE_RESUME_S:.0f}s) "
                          f"→ 强制结账")
                break
    except Exception as e:
        log.error(f"book {bid} 主循环异常: {e}")
        if spawned_next[0] and out_stream[0]:
            try:
                _rq, _dq, _eq, _px, _th, _st, _m = out_stream[0]
                for _p in _px:
                    if _p.is_alive():
                        _p.terminate()
                _st["stop"].set()
            except Exception:
                pass
            out_stream[0] = None
    # 书已完全结束仍未触发(极短书等) → 补一次触发(此时 remain≈0 必过门控)
    if next_job is not None and not spawned_next[0]:
        try:
            _maybe_prerender_next()
        except Exception as e:
            log.error(f"book {bid} 补渲失败: {e}")

    alive = [t.name for t in threads if t.is_alive()]
    if alive:
        # 2026-10-03 诊断补强: 只报"哪些线程没退出"不足以定位 —— 关键是 **END 屏障计数**
        # 与 **各队列积压**。END 收尾靠"数满 CPU_STAGE_THREADS 个 END"才向下游转发
        # (见 _det_prep / _rec_prep 的 cnt==CPU_STAGE_THREADS 分支): 只要有线程提前死掉,
        # 计数永远到不了 8 → 屏障 wait(WAIT_END_S=300) 超时 → 日志静默恰好 ~300s → 看门狗杀。
        # 实测 43306/43308 的静默时长是 302~325s, 与 WAIT_END_S 吻合, 故首要怀疑此屏障。
        try:
            _q = ("det_in=%d det_out=%d crop=%d rec_in=%d rec_out=%d"
                  % (det_in_q.qsize(), det_out_q.qsize(), crop_q.qsize(),
                     rec_in_q.qsize(), rec_out_q.qsize()))
        except Exception as _e:
            _q = "qsize 读取失败: %r" % (_e,)
        try:
            _cnt = ("det_prep_cnt=%s/%d rec_prep_cnt=%s/%d"
                    % (det_prep_state.get("cnt"), CPU_STAGE_THREADS,
                       rec_prep_state.get("cnt"), CPU_STAGE_THREADS))
        except Exception as _e:
            _cnt = "cnt 读取失败: %r" % (_e,)
        log.error(f"[salvage-diag] book {bid} 卡死现场: {_cnt} | {_q} | "
                  f"存活 {len(alive)}/{len(threads)}: {alive}")
    # 结账判据从"只看线程是否退出"改成"**线程未退出 或 有缺页**都结账".
    # 原因: 引入 stall-break 后, 卡死链会被放通、线程能干净退出, 但**缺页依旧存在**;
    # 若仍只用 `if alive:` 判断, 这种书会既不 salvage 也不 fail —— 永远留在 state 里
    # 不落库(既不完成也不重排), 变成静默黑洞。缺页与否本来就是同一套策略要处理的事。
    _short = max(0, npages - done_pages)
    if alive or _short:
        # 2026-10-01 收尾抢救: 以前这里直接 os._exit(1) —— 父进程收不到书结束信号,
        # 已算好的页全部丢弃, 同一本书被无限重跑(book 12067 实测 5 轮 / 19.7h)。
        # 现在: 先给父进程发"本书结束(附实收页数)", 让它**按实收页数结账落库**,
        # 再决定是否需要终止整个 worker(避免引擎并发污染)。
        _frac = (_short / float(npages)) if npages else 0.0
        ok = (V6_SALVAGE and npages > 0
              and done_pages > 0
              and (done_pages / float(npages)) >= SALVAGE_MIN_FRAC
              and _short <= SALVAGE_MAX_PAGES
              and _frac <= SALVAGE_MAX_FRAC)
        if ok:
            log.warning(
                f"[salvage] book {bid} 流水线线程未退出({len(alive)} 个: {alive[:6]}) → "
                f"先结账: 实收 {done_pages}/{npages} 页(缺 {_short} 页 = {_frac*100:.2f}%), "
                f"准备带告警落库, 不再丢弃整轮成果")
            # 说明: 卡死发生在 det_post/rec_prep/GPU 的环形等待上, 滞留在这些 CPU 队列里的
            # 页**无法**在此刻被救回(线程已不动, 没有消费者能再处理它们)。所以这里不做
            # 假装掏队列的动作 —— done_pages 就是权威的"已送达父进程"页数, 照实结账。
            try:
                result_q.put(("end", bid, done_pages, npages, "salvaged"))
            except Exception as _e:
                log.error(f"[salvage] book {bid} 发送结束信号失败: {_e!r}")
            _set_abort_worker(True)     # 让 _pipe1_worker 处理完本书后退出(不再领新活)
            # 清理本书 spawn 的渲染进程与预渲染 crew, 避免泄漏占显存
            try:
                for _rp in (rps or []):
                    if _rp.is_alive():
                        _rp.terminate()
            except Exception:
                pass
            try:
                if prep_state is not None:
                    prep_state["stop"].set()
            except Exception:
                pass
            return None
        log.error(f"[salvage] book {bid} 成果不足(实收 {done_pages}/{npages}, 缺 {_short} 页 "
                  f"= {_frac*100:.1f}%, 低于 MIN_FRAC={SALVAGE_MIN_FRAC} 或超 MAX_PAGES="
                  f"{SALVAGE_MAX_PAGES}) → 判失败; 线程未退出: {alive[:6]}")
        try:
            result_q.put(("err", bid,
                          f"流水线收尾缺陷: 实收 {done_pages}/{npages} 页(缺 {_short} 页)"))
            # 2026-10-03: 这里原来是 `os._exit(1)` —— 硬杀进程时 multiprocessing 队列里的
            # err 消息**常常还没 flush 出去**, 父进程只看到"进程中断", 于是把同一本书重新入队,
            # 造成"卡死→丢掉整本→重排→再卡死"的死循环(43306/43308 实测各 4 轮)。
            # 改为与 salvage 分支同样的**优雅退出**: 先把 err 送出去(附 1s flush 余量),
            # 再置 abort 让 worker 处理完本书后自己退出, 由父进程重启一个干净 worker。
            time.sleep(1.0)
        except Exception:
            pass
        _set_abort_worker(True)
        try:
            for _rp in (rps or []):
                if _rp.is_alive():
                    _rp.terminate()
        except Exception:
            pass
        try:
            if prep_state is not None:
                prep_state["stop"].set()
        except Exception:
            pass
        return None
    log.info(f"[diag] book {bid} end: npages={npages} done_pages={done_pages} "
             f"entry={CD['entry']} prep={CD['prep']} det={CD['det']} "
             f"post={CD['post']} rp={CD['rp']} mode={'C' if mode_c else 'A'}")
    return out_stream[0]


# ============================================================
# 预热
# ============================================================
def _warmup_shapes(eng):
    print("[pipe1] warmup det (%s)..." % ("32-align bucket" if DET_BUCKET else "fixed 960x960"), flush=True)
    _det_sizes = ((960, 640), (640, 960), (960, 960)) if DET_BUCKET else ((960, 960),)
    for (_dh, _dw) in _det_sizes:
        dummy = np.zeros((_dh, _dw, 3), dtype=np.uint8)
        try:
            x, _ = eng.det_preprocess(dummy)
            H, W = x.shape[2], x.shape[3]
            ph, pw = _det_pad_shape(H, W)
            if (H, W) != (ph, pw):
                xp = np.zeros((1, 3, ph, pw), dtype=np.float32)
                xp[:, :, :H, :W] = x
                x = xp
            eng.det_infer(x)
        except Exception as e:
            print(f"[pipe1] det warmup {_dh}x{_dw} fail: {e}", flush=True)
    # rec 动态宽度预热: 覆盖常见宽度桶 96..512 (step 32, 14桶)
    # 2026-09-09 B2: V6_BATCH_TIER=1 时按 8/16/24 档位各预热一遍(稀疏页补零档位)
    print("[pipe1] warmup rec dynamic width 96..512 (14 buckets)...", flush=True)
    warmed = 0
    _B = int(os.environ.get("REC_MAX_BATCH", "24"))
    _tiers = [8, 16, _B] if os.environ.get("V6_BATCH_TIER", "0") == "1" else [_B]
    for _b in _tiers:
        for w in range(96, 513, 32):
            try:
                eng.sess_rec.run(None, {"x": np.zeros((_b, 3, 48, w), dtype=np.float32)})
                warmed += 1
            except Exception as e:
                print(f"[pipe1] rec warmup B={_b} W={w} fail: {e}", flush=True)
            time.sleep(0.15)
    # 兜底: 最宽档 960 也预热(整行大字/表格页可能超 512)
    for _b in _tiers:
        try:
            eng.sess_rec.run(None, {"x": np.zeros((_b, 3, 48, 960), dtype=np.float32)})
            warmed += 1
        except Exception:
            pass
    print(f"[pipe1] warmup done ({warmed} rec width buckets @ batch {_B})", flush=True)


# ============================================================
# 流水线进程 (单 worker, 处理队列)
# ============================================================
def _pipe1_worker(task_q, result_q):
    import os as _os
    # 2026-09-04 14:27: 各 CPU 阶段分散 8-16 核。
    # OMP 控制 worker 内 numpy/opencv 数值计算线程数(det_prep/rec_prep/rec_decode
    # 内部), 8 线程与渲染 8 进程 + crop池 8 配合, 单阶段满载不超 16 核。
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        _os.environ.setdefault(_k, "8")

    V6Engine = _load_engine()
    eng = V6Engine()
    _warmup_shapes(eng)

    in_stream = None   # 上一本尾段预渲染好的本书渲染流 (bufq, errq, procs)
    # 2026-10-02 防"连环毁库": 若连续多本都在极短时间内异常失败(典型是环境级故障,
    # 例如 worker 被 spawn 成 daemon 导致无法创建渲染子进程), 旧行为会把**队列里每一本**
    # 都按重试/终止策略处理掉, 实测 19 秒内把 465 本全部标成 failed。这里改成:
    # 连续 >= FASTFAIL_N 本瞬时失败 → 判定为环境级故障, 停止领新活并大声报错,
    # 让书留在队列里等修复后重跑, 而不是被批量判死。
    _fastfail_n = 0
    _fastfail_bids = []
    _bookfail_n = 0      # 2026-10-23: 连续"书级缺陷"(坏文件)失败计数, 不参与环境级熔断
    while True:
        # 2026-10-01: 抢救过(线程未退出)之后不再领新活 —— 本进程流水线状态已不确定,
        # 干净退出让父进程重启一个新 worker, 避免污染下一本。
        if _abort_requested():
            log.warning("[salvage] 本 worker 已抢救过一本书, 按既定策略退出(由父进程重启)")
            break
        item = task_q.get()
        if item is None:
            break
        job, next_job = item   # (bid,path,ext,ancient) + 下一本(或 None)
        bid, path, ext, ancient = job
        t0 = time.time()
        try:
            in_stream = _run_book(eng, path, ancient, bid, result_q,
                                  in_stream=in_stream, next_job=next_job)
            elapsed = time.time() - t0
            log.info(f"完成 {bid} ({elapsed:.0f}s)")
            _fastfail_n = 0
            _fastfail_bids = []
            _bookfail_n = 0
        except Exception as e:
            log.error(f"流水线异常 {bid}: {e}")
            import traceback
            log.error(traceback.format_exc())
            # 2026-10-23: 坏文件(PDFium 打不开 / 渲染失败)是**书级缺陷**, 不计入环境级熔断。
            # 事故: 10-23 10:20, 队首一段被截断的小文件连续 7 本 PdfiumError -> 触发 fatal,
            #       产线停摆(队列 2.6 万本干等, 需人工拉起)。全库已知 850 本坏书, 且按 size ASC
            #       排序时坏文件天然聚在队首 => 必然复发。
            # 环境级故障(spawn 被禁 / 盘掉线 / 引擎起不来)的异常文本不含下列特征, 仍正常熔断。
            _es = str(e)
            _book_level = ("Pdfium" in _es) or ("Failed to load document" in _es) \
                          or ("渲染失败" in _es) or ("Failed to load page" in _es)
            if _book_level:
                _bookfail_n += 1
                if _bookfail_n % 20 == 0:
                    log.warning(f"[bookfail] 连续 {_bookfail_n} 本属坏文件级失败(不熔断, 继续领活)")
            else:
                _bookfail_n = 0
            # 2026-10-02 环境级故障熔断: 瞬时失败(如 spawn 被禁)不该把整队列判死。
            if (time.time() - t0) < FASTFAIL_SECS and not _book_level:
                _fastfail_n += 1
                _fastfail_bids.append(bid)
                if _fastfail_n >= FASTFAIL_N:
                    log.error(
                        f"!!! 环境级故障: 连续 {_fastfail_n} 本在 {FASTFAIL_SECS:.0f}s 内异常失败 "
                        f"({_fastfail_bids[-FASTFAIL_N:]}) —— 停止领取新任务, 队列保持不动等人工修复。"
                        f" 典型原因: worker 被 spawn 成 daemon(无法创建渲染子进程)。")
                    try:
                        result_q.put(("fatal", bid,
                                      f"环境级故障: 连续 {_fastfail_n} 本瞬时失败; 队列已保留"))
                    except Exception:
                        pass
                    break
            else:
                _fastfail_n = 0
                _fastfail_bids = []
            result_q.put(("err", bid, f"流水线异常: {e}"))
            # 2026-09-15: 渲染/预处理阶段异常(如损坏 PDF)也必须走重试/终止, 否则书停在
            # pending+error 且队列行已消费 → 既不计失败也无法终态(曾被孤儿子重入规则反复拉起)。
            try:
                _err = f"流水线异常: {e}"
                # 2026-09-15 修正: 此上下文没有书字典 b, 需自行查 DB 取 hash/qid
                _bid_i = int(bid) if str(bid).isdigit() else None
                if _bid_i is not None:
                    import sqlite3 as _sq
                    _c = _sq.connect(config.DB_PATH)
                    _row = _c.execute("SELECT hash FROM books WHERE id=?", (_bid_i,)).fetchone()
                    _q = _c.execute("SELECT id, attempts FROM queue WHERE book_id=? AND stage='ocr'", (_bid_i,)).fetchone()
                    _c.close()
                    if _row:
                        _hash = _row[0]
                        if _q and ((_q[1] or 0) + 1) < config.MAX_ATTEMPTS:
                            db.bump_attempt(_q[0])
                            db.requeue_with_backoff(_q[0], delay_s=30)
                            db.mark_status(_hash, "pending", stage="ocr", error=_err)
                        else:
                            db.mark_status(_hash, "failed", stage="ocr", error=_err)
                            if _q:
                                db.done_task(_q[0])
                        log.info(f"[pipeline-err] book {bid} 已按策略处理(重试或终态)")
            except Exception as _e2:
                log.error(f"pipeline-err 处理失败 {bid}: {_e2}")
            if in_stream is not None:
                # 丢弃可能已损坏的预渲染+预处理流(终止渲染进程 + 停 crew)
                try:
                    _rq, _dq, _eq, _px, _th, _st, _m = in_stream
                    for _p in _px:
                        if _p.is_alive():
                            _p.terminate()
                    _st["stop"].set()
                except Exception:
                    pass
                in_stream = None


# ============================================================
# --file 直喂 bench 模式 (不读队列不写库, 零状态污染)
# ============================================================
def _bench_file(path, ancient=False, max_pages=0, target_pages=0):
    """对单个 PDF/图片文件直接跑完整流水线, 只数页数与吞吐, 不写入 kb.db。
    在子线程跑 _run_book, 主线程实时消费 result_q 打印页/s, 便于 py-spy 采样。
    """
    ctx = mp.get_context("spawn")
    rq = ctx.Queue()
    V6Engine = _load_engine()
    eng = V6Engine()
    _warmup_shapes(eng)

    counter = {"pages": 0, "npages": -1}
    stop = threading.Event()
    _dump_path = os.environ.get("V6_BENCH_DUMP", "")
    _dump = {} if _dump_path else None

    def _runit():
        try:
            _run_book(eng, path, ancient, "bench", rq)
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            stop.set()

    rt = threading.Thread(target=_runit, daemon=True, name="bench_book")
    rt.start()

    t_full0 = time.time()
    log.info(f"[bench-file] start {path} ancient={ancient}")
    last_t = time.time()
    last_n = 0
    try:
        while not stop.is_set():
            try:
                item = rq.get(timeout=1)
            except Exception:
                item = None
            if item is None:
                continue
            kind = item[0]
            if kind == "n":
                counter["npages"] = item[2]
                log.info(f"[bench-file] npages={item[2]}")
            elif kind == "r":
                i = item[2]
                if i >= 0:
                    counter["pages"] += 1
                    if _dump is not None:
                        _dump[str(i)] = item[3]
            now = time.time()
            if now - last_t >= 10:
                n = counter["pages"]
                dt = now - last_t
                log.info(f"[bench-file] +{n-last_n}页/{dt:.0f}s = "
                         f"{(n-last_n)/dt:.2f}页/s (cum {n})")
                last_t, last_n = now, n
            if (max_pages and counter["pages"] >= max_pages) or (
                    target_pages and counter["npages"] > 0
                    and counter["pages"] >= target_pages):
                log.info("[bench-file] reached target, terminating")
                break
    finally:
        total = time.time() - t_full0
        n = counter["pages"]
        log.info(f"[bench-file] done: {n}页/{total:.0f}s = {n/total:.2f}页/s")
        log.info(f"[bench-file] npages={counter['npages']}")
        if _dump is not None:
            try:
                import json as _json
                with open(_dump_path, 'w', encoding='utf-8') as _f:
                    _json.dump(_dump, _f, ensure_ascii=False)
                log.info(f"[bench-file] dump saved: {_dump_path} ({len(_dump)} pages)")
            except Exception as _e:
                log.error(f"[bench-file] dump fail: {_e}")
    return n, total, counter["npages"]


# ============================================================
# 主编排器
# ============================================================
def run_pipeline(books, limit, workers=1):
    assert workers == 1, "pipe1 仅支持 workers=1"

    ctx = mp.get_context("spawn")
    task_q = ctx.Queue()
    result_q = ctx.Queue()

    books_by_id = {}
    n = len(books)
    for idx, b in enumerate(books):
        books_by_id[b["book_id"]] = b
        job = (b["book_id"], b["path"], b["ext"],
               b.get("text_class") == "ancient")
        nxt = None
        if idx + 1 < n:
            nb = books[idx + 1]
            nxt = (nb["book_id"], nb["path"], nb["ext"],
                   nb.get("text_class") == "ancient")
        task_q.put((job, nxt))   # 预渲染链: 每本带"下一本"线索
    task_q.put(None)

    state = {}
    pending = {}
    done_count = 0
    failed_count = 0
    processed = 0
    pages_done = 0
    stop = False
    force_fin = set()   # 2026-10-01: 收尾抢救 → 强制结账的 book_id 集合
    fatal_seen = []     # 2026-10-02: worker 报告的环境级故障信息

    # 2026-10-01 页级断点: bid -> checkpoint.Ckpt
    # 每页 OCR 结果一到就落盘(flush+fsync); 整本完成才删除台账并写 .txt/落库。
    # 暂停/终止/重启时, 未完成书的台账即"未完成页"残留, 由 checkpoint.recover_stale()
    # 在下次启动时删除并把书重新入队 → 已丢弃的半本页不会污染产物。
    _ckpt = {}

    def ckpt_of(bid):
        return _ckpt.get(bid)

    def ckpt_open(bid, npages):
        """开一本书的页级台账(meta 行)。"""
        c = _ckpt.get(bid)
        if c is not None:
            return c
        b = books_by_id.get(bid)
        if not b or not b.get("hash"):
            return None
        c = checkpoint.Ckpt(b["hash"], bid=bid, npages=npages)
        try:
            c.open()
        except Exception as e:
            log.warning(f"[ckpt] book {bid} 开台账失败: {e!r}")
        _ckpt[bid] = c
        return c

    def ckpt_close(bid, ok=False):
        """收尾台账: ok=True(整本成功)删除; 否则保留给 recover_stale() 清理。"""
        c = _ckpt.pop(bid, None)
        if c is None:
            return
        try:
            if ok:
                c.finish_ok()
            else:
                c.close()
        except Exception as e:
            log.warning(f"[ckpt] book {bid} 收尾台账异常: {e!r}")

    _gap = {"last_ts": None, "last_bid": None}  # 书间切换空窗统计

    def apply_result(bid, idx, text, conf):
        nonlocal pages_done
        if idx < 0:  # 书结束哨兵
            return
        st = state.get(bid)
        if st is None:
            pending.setdefault(bid, []).append((idx, text, conf))
            return
        st["received"] += 1
        pages_done += 1
        if st["received"] == 1:
            # 每本书首个整页结果到达 → 测书间 GPU 空窗
            now = time.time()
            if _gap["last_bid"] is not None and _gap["last_bid"] != bid \
                    and _gap["last_ts"] is not None:
                log.info(f"[gap] 书间空窗 ≈ {now - _gap['last_ts']:.1f}s "
                         f"(上本 {_gap['last_bid']} 末页 → 本 {bid} 首页)")
            _gap["last_bid"] = bid
            _gap["last_ts"] = now
        _gap["last_ts"] = time.time()
        if text.strip():
            st["texts"][idx] = page_marker(idx + 1) + text
        st["confs"].append(conf)
        # 2026-10-01 页级断点: 该页已完整解码 → 立即落盘(一页一提交)。
        # 这样即使被 taskkill /T 硬杀, 台账里也保有"这一页做过"的凭证;
        # 未完成书由 recover_stale() 连同台账一起丢弃并重排。
        try:
            c = ckpt_open(bid, st.get("expected"))
            if c is not None:
                c.page(idx, text, conf)
        except Exception as e:
            log.warning(f"[ckpt] book {bid} 页 {idx} 落盘失败: {e!r}")

    # 2026-10-06 归档有界化(见 finalize 里的注释): 在独立线程里跑归档, 超时就放弃。
    # 注意: 若卡的是原生代码(C 层空转), 该线程无法被杀死, 会残留在后台占一个核 —— 但
    # **不影响本书落库与后续书继续处理**, 这比"整个 finalize 永久卡死"好得多。
    _ASSETS_TIMEOUT_S = float(os.environ.get("V6_ASSETS_TIMEOUT_S", "180") or 180)

    def _assets_bounded(fn, timeout_s, tag):
        import threading
        box = {}

        def _w():
            try:
                box["r"] = fn()
            except Exception as _e:      # noqa: BLE001
                box["e"] = _e
        _th = threading.Thread(target=_w, daemon=True, name="assets")
        _th.start()
        _th.join(timeout_s)
        if _th.is_alive():
            log.warning(f"[assets] {tag} 归档超时 {timeout_s:.0f}s → 放弃本次归档"
                        f"(书仍按实收正常落库); 卡住的线程残留在后台")
            return None
        if "e" in box:
            raise box["e"]
        return box.get("r")

    def finalize(b, st):
        nonlocal done_count, failed_count
        err = st.get("error")
        if err is None:
            full = "\n".join(st["texts"][i] for i in sorted(st["texts"]))
            confs = st["confs"]
            conf = sum(confs) / len(confs) if confs else 0.0
            # 2026-09-08 质量门: 行宽 sanity(防 det 坐标类回归静默损坏)。仅告警, 不自动重排。
            if not st.get("ancient"):
                try:
                    _ls = [len(x) for x in full.split("\n") if len(x) > 1]
                    if len(_ls) > 30:
                        _s = sorted(_ls)
                        _p90 = _s[int(len(_s) * 0.9)]
                        if _p90 <= 20:
                            log.warning(f"[coord-gate] book {bid} 行宽 p90={_p90} 疑似截断, 请抽检")
                except Exception:
                    pass
            vr = valid_char_ratio(full)
            final_conf = round(min(conf * 0.7 + vr * 0.3, 1.0), 4)
            if st.get("ancient"):
                final_conf = round(final_conf * 0.85, 4)
            if len(full.strip()) < config.MIN_TEXT_CHARS:
                if b["ext"] in config.IMAGE_FORMATS:
                    try:
                        src = b["path"]
                        dst = shard_path(config.IMAGE_DIR, b["hash"], b["ext"])
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copyfile(src, dst)
                    except Exception as e:
                        err = f"原图入库失败: {e}"
                    else:
                        db.mark_status(b["hash"], "done", stage="ocr",
                                       confidence=round(final_conf, 4),
                                       text_class="image", tags="image_kept",
                                       error=None)
                        db.done_task(b["qid"])
                        done_count += 1
                        return "done"
                else:
                    err = f"OCR 结果过短({len(full.strip())}字)"
        if err is not None:
            if b["attempts"] + 1 < config.MAX_ATTEMPTS:
                db.bump_attempt(b["qid"])
                db.requeue_with_backoff(b["qid"], delay_s=30)
                db.mark_status(b["hash"], "pending", stage="ocr", error=err)
            else:
                db.mark_status(b["hash"], "failed", stage="ocr", error=err)
                db.done_task(b["qid"])
            failed_count += 1
            return "failed"
        _arch_done_evt = None
        try:
            # 2026-09-17 A/B 资产归档(写盘侧, 不改 OCR 数值):
            #  A 少字页原图 -> images/pages/...   B 页内插图 -> images/figs/...
            # 2026-10-06 有界化: 归档是**可选写盘产物**, 不能拖死 finalize。实测节点 book 8722
            # (数学百科全书 卷3, 1061 页) 15:24:14 开始归档 → 父进程空转 100% CPU 一个多小时
            # 不返回, 其后 5 本书(~3,900 页)的 finalize 全部排队 → 结果落不了库、node_merge
            # 看不到(=白算)。与裁剪池同一套"有界等待 + 降级"路数: 超时就放弃本次归档继续落库。
            import archive_assets as _assets
            arch = None
            # 2026-11-01 历史事故 修复②: 归档改**真异步**。
            #   旧行为: _assets_bounded 只是给了 180s 超时, 主线程仍在这里等 —— 消费者停摆,
            #   而 8 个渲染进程 + crew 继续往有界队列里灌页, 10-30 15:21 就是这样在 20 秒内
            #   把内存从 37GB 顶到 86GB。现在: 归档丢到后台线程(串行, 并发上限 1), 主线程立刻
            #   往下写文本/落库/开下一本; 后台归档完成后再把 "[图片: ..]/[插图: ..]" 标记
            #   合并回文本并原子覆盖写。V6_ARCHIVE_ASYNC=0 可退回旧的同步行为。
            _arch_async = os.environ.get("V6_ARCHIVE_ASYNC", "1") not in ("0", "false", "False")
            if _assets.enabled():
                _lows = [i for i, t in st["texts"].items()
                         if len(t.strip()) < config.MIN_TEXT_CHARS]
                _bx = st.get("boxes") or None
                if _arch_async:
                    _txt_snap = dict(st["texts"])
                    _ev = threading.Event()
                    _arch_done_evt = _ev
                    _ap, _ae, _ah = b["path"], b["ext"], b["hash"]
                    _abid = b["book_id"]
                    _aout = shard_path(config.OCR_DIR, _ah, ".txt")

                    def _bg_arch(_ap=_ap, _ae=_ae, _ah=_ah, _lows=_lows, _bx=_bx,
                                 _txt=_txt_snap, _abid=_abid, _aout=_aout, _ev=_ev):
                        try:
                            with _ARCH_SEM:
                                _a = _assets_bounded(
                                    lambda: _assets.archive_book(_ap, _ae, _ah, _lows, page_boxes=_bx),
                                    _ASSETS_TIMEOUT_S, f"book {_abid}")
                            if not _a:
                                return
                            _pg = _a.get("pages") or {}
                            _fg = _a.get("figs") or {}
                            if not _pg and not _fg:
                                return
                            for _i, _rel in _pg.items():
                                _txt[_i] = (_txt.get(_i, "") + f"\n[图片: {_rel}]\n")
                            for _i, _rels in _fg.items():
                                _txt[_i] = (_txt.get(_i, "") + "".join(f"\n[插图: {_r}]\n" for _r in _rels))
                            _full2 = "\n".join(_txt[_i] for _i in sorted(_txt))
                            if not _ev.wait(180):
                                log.warning(f"[assets] book {_abid} 文本未落盘(180s), 异步归档直接覆盖写")
                            _tmp = _aout + ".arch.tmp"
                            with open(_tmp, "w", encoding="utf-8", errors="replace") as _f:
                                _f.write(_full2)
                            os.replace(_tmp, _aout)
                            log.info(f"[assets] book {_abid} 异步归档落盘: 页图 {len(_pg)} "
                                     f"插图 {sum(len(v) for v in _fg.values())}")
                        except Exception as _ee:
                            log.warning(f"[assets] book {_abid} 异步归档异常(不影响OCR): {_ee!r}")

                    threading.Thread(target=_bg_arch, daemon=True,
                                     name=f"arch{b['book_id']}").start()
                else:
                    arch = _assets_bounded(
                        lambda: _assets.archive_book(b["path"], b["ext"], b["hash"], _lows,
                                                     page_boxes=st.get("boxes") or None),
                        _ASSETS_TIMEOUT_S, f"book {b['book_id']}")
            if arch is not None:
                _ch = False
                for i, rel in (arch.get("pages") or {}).items():
                    st["texts"][i] = (st["texts"].get(i, "") + f"\n[图片: {rel}]\n")
                    _ch = True
                for i, rels in (arch.get("figs") or {}).items():
                    st["texts"][i] = (st["texts"].get(i, "") + "".join(f"\n[插图: {r}]\n" for r in rels))
                    _ch = True
                if _ch:
                    full = "\n".join(st["texts"][i] for i in sorted(st["texts"]))
                    log.info(f"[assets] book {b['book_id']} 归档: 页图 {len(arch.get('pages') or {})} "
                             f"插图 {sum(len(v) for v in (arch.get('figs') or {}).values())}")
        except Exception as _e:
            log.warning(f"[assets] book {b['book_id']} 归档异常(不影响OCR): {_e!r}")
        try:
            out = shard_path(config.OCR_DIR, b["hash"], ".txt")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w", encoding="utf-8", errors="replace") as f:
                f.write(full)
            if _arch_done_evt is not None:
                _arch_done_evt.set()   # 通知后台归档: 主文本已落盘, 可以合并标记后覆盖写
        except Exception as e:
            db.mark_status(b["hash"], "failed", stage="ocr", error=f"写文件失败: {e}")
            db.done_task(b["qid"])
            failed_count += 1
            return "failed"
        # 2026-10-01 收尾抢救标记: 缺页的书仍然入库(不浪费整轮算力), 但 tags/error
        # 必须显式可检索, 便于日后定向补页或重跑。
        _short = int(st.get("shortfall") or 0)
        # 2026-11-16 测试钩子（仅测试用，默认 0 不生效）: 强制把本书当成"缺 N 页"，
        # 用来在装置/演练里触发 salvage 分支，验证"抢救后立即退出"的行为。
        _force = int(os.environ.get("V6_TEST_FORCE_SHORT", "0") or 0)
        if _force > 0:
            log.warning(f"[test] book {b['book_id']} 强制注入缺页 {_force} 页（V6_TEST_FORCE_SHORT）")
            _short = _force
        _tags = []
        if st.get("ancient"):
            _tags.append("ancient_low_confidence")
        # 2026-11-11 历史事故（用户决定）: **缺页就直接重跑**，不再默认按实收落库。
        #   原行为: 缺页也写 done + salvaged_short_N，靠人工补页（历史累计 11 本 / 855 页）。
        #   新行为: 缺页 → 保持 pending、队列 attempts+1、并把这本书追加到**本轮队列尾部**
        #           立即重跑；只有连续重跑 V6_SHORT_RETRY_MAX 次仍缺页，才退回"按实收落库+打标"。
        if _short:
            _att = int(b.get("attempts") or 0)
            _max = int(os.environ.get("V6_SHORT_RETRY_MAX", "2"))
            if _att < _max:
                try:
                    db.mark_status(b["hash"], "pending", stage="ocr",
                                   error=("缺页重跑 第%d次: 实收 %d/%d 缺 %d"
                                          % (_att + 1, st.get("received"),
                                             st.get("expected"), _short)))
                    _c = db.connect()
                    _c.execute("UPDATE queue SET attempts=attempts+1, next_at=0, stage='ocr' "
                               "WHERE id=?", (b["qid"],))
                    _c.commit()
                except Exception as _e:
                    log.error(f"[retry] book {b['book_id']} 重排失败: {_e!r}")
                log.warning(f"[retry] book {b['book_id']} 缺 {_short} 页"
                            f"({st.get('received')}/{st.get('expected')}) → 第 {_att + 1} 次重跑"
                            f"（上限 {_max} 次；本轮队列尾）")
                try:
                    _nb = dict(b)
                    _nb["attempts"] = _att + 1
                    books.append(_nb)
                except Exception:
                    pass
                # 2026-11-16 历史事故: 抢救结账后**立即退出 worker**，不再等监督器的 stall reaper。
                #   实测每个 salvage 之后流水线线程不退出 ⇒ 该 run 再无法领新书，
                #   要等 reaper（360–720s 阈值）taskkill 才重启，平均白扔 ~330 秒。
                #   安全性: 本书已落库(状态/台账都已提交)、重跑已入队；其余书的 queue 行未删、
                #   status 仍是 pending，下次 run 会重新 dequeue；半本书的台账由
                #   checkpoint.recover_stale() 在启动时清理。父监督器 30s 内会拉起新 run。
                log.warning("[salvage-exit] 抢救结账完成 → 立即退出本 worker，"
                            "由监督器重启（不再等 stall reaper）")
                try:
                    for _h in log.handlers:
                        try:
                            _h.flush()
                        except Exception:
                            pass
                except Exception:
                    pass
                os._exit(0)
                return "retry"
        if _short:
            _tags.append("salvaged_short_%d" % _short)
        db.mark_status(b["hash"], "done", stage="ocr",
                       confidence=final_conf,
                       text_class="ancient" if st.get("ancient") else "ocr",
                       tags=(",".join(_tags) if _tags else None),
                       error=("收尾抢救: 缺 %d 页(实收 %d/%d, %s)"
                              % (_short, st.get("received"), st.get("expected"),
                                 st.get("salvaged"))) if _short else None)
        if _short:
            log.warning(f"[salvage] book {b['book_id']} 已按实收落库, 缺 {_short} 页 "
                        f"(tag=salvaged_short_{_short}); 需要时用 ckpt 台账定向补页")
        try:
            db.fts_insert(b["book_id"], b["title"] or b["filename"], "", full)
        except Exception:
            pass
        db.done_task(b["qid"])
        done_count += 1
        return "done"

    def drain():
        nonlocal processed, stop
        while True:
            try:
                item = result_q.get_nowait()
            except Exception:
                break
            kind = item[0]
            if kind == "n":
                _, bid, npages, ancient = item
                state[bid] = {"expected": npages, "received": 0, "texts": {},
                              "confs": [], "error": None, "ancient": ancient, "boxes": {}}
                ckpt_open(bid, npages)
                if bid in pending:
                    for idx, text, conf in pending.pop(bid):
                        apply_result(bid, idx, text, conf)
            elif kind == "bx":
                # 2026-09-17 B策略: 该页 det 文字框(归一化到页面 0-1), 供"页内插图"判定
                _, bid, idx, bxs = item
                st = state.get(bid)
                if st is not None:
                    st.setdefault("boxes", {})[idx] = bxs
            elif kind == "r":
                _, bid, idx, text, conf = item
                if idx < 0 and bid in state:
                    st = state[bid]
                    log.info(f"[diag] book {bid} 哨兵: expected={st['expected']} "
                             f"received={st['received']} err={st.get('error')}")
                apply_result(bid, idx, text, conf)
            elif kind == "err":
                _, bid, msg = item
                st = state.get(bid)
                if st is None:
                    state[bid] = {"expected": 0, "received": 0, "texts": {},
                                  "confs": [], "error": msg, "ancient": False, "boxes": {}}
                else:
                    st["error"] = msg
            elif kind == "fatal":
                # 2026-10-02 环境级故障: worker 已停止领新活。记录并让主循环尽快收摊,
                # 不要继续把队列里剩下的书当"失败"处理。
                _, bid, msg = item
                fatal_seen.append(msg)
                log.error(f"[fatal] worker 报告环境级故障(book {bid}): {msg}")
            elif kind == "end":
                # 2026-10-01 收尾抢救信号: worker 在"线程未退出"时先把实收页数报上来。
                # (bid, received, expected, why) —— 一律**强制结账**, 按实收页数落库,
                # 不再让整轮成果被静默丢弃。
                _, bid, recv, exp, why = item
                st = state.get(bid)
                if st is None:
                    log.warning(f"[salvage] book {bid} 收到结束信号但无状态(实收 {recv})")
                    st = state[bid] = {"expected": exp, "received": 0, "texts": {},
                                       "confs": [], "error": None, "ancient": False,
                                       "boxes": {}}
                short = max(0, int(exp) - int(recv))
                st["salvaged"] = why
                st["shortfall"] = short
                st["expected"] = max(int(exp), 0)
                force_fin.add(bid)
                log.warning(f"[salvage] book {bid} 强制结账: 实收 {recv}/{exp} 页"
                            f"(缺 {short} 页, {why}) —— 按实收落库并告警标记")
        fin = [(bid, st) for bid, st in list(state.items())
               if st.get("error") is not None
               or bid in force_fin
               or (st["expected"] >= 0 and st["received"] >= st["expected"])]
        for bid, st in fin:
            state.pop(bid)
            b = books_by_id.get(bid)
            if not b:
                # 未知书(无元数据): 无法定位 hash, 台账仅作计数用途, 保留给启动清理
                ckpt_close(bid, ok=False)
                continue
            fin_q.put((b, st))
            # 页级断点收尾: finalize() 已把整本落盘/落库, 台账(已完成页的副本)删除;
            # 失败/未完成书的台账保留在磁盘上, 等下次启动 recover_stale() 丢弃。
            ckpt_close(bid, ok=(st.get("error") is None))
            processed += 1
            if limit and processed >= limit:
                stop = True

    # 2026-10-01 修复"书切换/归档挂死": finalize() -> archive_book() 会在主线程里
    # 用 pypdfium 重新逐页渲染整本书(实测大书 >300s)。期间 20s 一次的进度日志停更 ->
    # reaper 判定卡死 taskkill /T -> 已算完的书白跑重来(40587 多次重跑)。
    # 改为: 主循环只把 (b, st) 入队, 由后台单线程串行 finalize。
    # 行为等价(仍按书序串行), 但进度日志与 result_q 消费不再被归档阻塞。
    fin_q = queue.Queue()

    def _finalizer():
        while True:
            it = fin_q.get()
            if it is None:
                return
            _b, _st = it
            _t0 = time.time()
            # 2026-10-01 心跳: 大书的 finalize(尤其 archive_book 要逐页重渲染)实测可 >300s,
            # 而看门狗用「pipe1 日志 >300s 未更新」判定卡死 → 会 taskkill 一个**正在正常干活的**
            # 进程(这本身就是"同一本书反复被杀重跑"的一个直接成因)。
            # 这里在开始/结束时各写一行日志, 让日志龄始终新鲜, 消除这类误杀。
            log.info(f"[finalize] 开始归档/落库 book {_b.get('book_id')} "
                     f"(页数 {len(_st.get('texts') or {})})")
            try:
                _r = finalize(_b, _st)
                _dt = time.time() - _t0
                log.info(f"[finalize] 完成 book {_b.get('book_id')} "
                         f"耗时 {_dt:.0f}s (result={_r})")
                if _dt > 30:
                    log.warning(f"[finalize] book {_b.get('book_id')} 归档/落库耗时 {_dt:.0f}s (result={_r})")
            except Exception as _e:
                log.error(f"[finalize] book {_b.get('book_id')} 异常: {_e!r}")

    _fin_th = threading.Thread(target=_finalizer, daemon=True, name="finalizer")
    _fin_th.start()

    # !! 关键: 该 worker 必须是 **非 daemon**(daemon=False)。
    # 它内部要用 multiprocessing spawn 出 8 个渲染子进程, 而 Python 规定
    # "daemonic processes are not allowed to have children" —— daemon=True 时
    # 每本书都会在 _spawn_renderers 处抛 AssertionError, 直接 0 页失败。
    # (2026-09-29 节点侧发现并修过; 2026-10-02 合回工作区副本, 避免再次被覆盖。)
    _worker_daemon = os.environ.get("V6_WORKER_DAEMON", "0") in ("1", "true", "True")
    proc = ctx.Process(target=_pipe1_worker,
                       args=(task_q, result_q),
                       daemon=_worker_daemon)
    proc.start()

    log.info(f"=== pipe1 启动 | limit={limit} | 队列剩余 {db.queue_remaining('ocr')} ===")
    # 2026-10-02: 把"在途上限"和"推理后端"也打进 [cfg]。本日两次吃了没打日志的亏 ——
    # 一次无法核实 V6_REC/DET_PENDING_MAX 是否生效, 一次无法核实 TensorRT 是否真的启用
    # (ORT 在 TRT provider 初始化失败时会**静默回落 CUDA**, 只看页速率分不出来)。
    log.info(f"[cfg] mem_budget={MEM_BUDGET_MB}MB wait={MEM_WAIT_S:.0f}s "
             f"qscale={Q_SCALE} big_book={BIG_BOOK_PAGES}p×{BIG_BOOK_SCALE} "
             f"prec={os.environ.get('V6_PRECISION','fp32')} "
             f"argmax={os.environ.get('V6_REC_ARGMAX','0')} "
             f"threads={CPU_STAGE_THREADS} tail={PRERENDER_TAIL} "
             f"inflight=det{DET_PENDING_MAX}/rec{REC_PENDING_MAX} "
             f"bucket={int(DET_BUCKET)} "
             f"provider={os.environ.get('V6_PROVIDER','cuda')}"
             f"/{os.environ.get('V6_TRT_SCOPE','-')}"
             f"/trtfp16={os.environ.get('V6_TRT_FP16','-')}")
    last_log = time.time()
    try:
        while True:
            time.sleep(0.5)
            drain()
            if time.time() - last_log > 20:
                last_log = time.time()
                log.info(f"进度: 已处理 {processed}, 完成 {done_count}, "
                         f"失败 {failed_count}, 页数 {pages_done}, "
                         f"队列剩余 {db.queue_remaining('ocr')}")
            if fatal_seen and proc.is_alive():
                # 环境级故障: 立即收摊, 不要再领新书(worker 自己已经 break 了)
                log.error(f"[fatal] 环境级故障, 停止领取新任务: {fatal_seen[-1]}")
                proc.terminate()
                proc.join(timeout=10)
                drain()
                for bid in list(_ckpt):
                    ckpt_close(bid, ok=False)
                state.clear()
                pending.clear()
                break
            if not proc.is_alive():
                drain()
                orphans = [(bid, st) for bid, st in state.items()
                           if not (st.get("error") is not None
                                   or (st["expected"] >= 0
                                       and st["received"] >= st["expected"]))]
                for bid, st in orphans:
                    st["error"] = st.get("error") or "处理进程中断"
                for bid, st in orphans:
                    b = books_by_id.get(bid)
                    if b:
                        fin_q.put((b, st))
                        processed += 1
                # 页级断点: 中断书的台账**保留在磁盘**上, 交由下次启动
                # checkpoint.recover_stale() 删除残留并把书重新入队(丢弃未完成页)。
                for bid in list(_ckpt):
                    ckpt_close(bid, ok=False)
                state.clear()
                pending.clear()
                break
            if stop:
                proc.terminate()
                proc.join(timeout=5)
                drain()
                for bid in list(_ckpt):
                    ckpt_close(bid, ok=False)
                state.clear()
                pending.clear()
                break
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        # 兜底: 任何退出路径都不留打开的文件句柄(残留判归 recover_stale)
        for bid in list(_ckpt):
            ckpt_close(bid, ok=False)

    fin_q.put(None)
    _fin_th.join(timeout=3600)
    if _fin_th.is_alive():
        log.warning(f"[finalize] 归档线程超时未结束, 待归档 {fin_q.qsize()} 本")
    log.info(f"=== pipe1 完成: 处理 {processed}, 完成 {done_count}, "
             f"失败 {failed_count}, 页数 {pages_done} ===")
    return done_count, failed_count, pages_done


# ============================================================
# 入口
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="pipe1: 单流水线 OCR")
    ap.add_argument("--limit", type=int, default=0, help="最大处理本数")
    ap.add_argument("--bench", action="store_true", help="测速模式(10本)")
    ap.add_argument("--book-hash", type=str, default=None, help="仅处理指定 hash 的单书")
    ap.add_argument("--shard-mod", type=int, default=1, help="多实例分片: 总片数(默认1=单实例)")
    ap.add_argument("--shard-idx", type=int, default=0, help="多实例分片: 本实例片号(book_id %% shard_mod == shard_idx)")
    ap.add_argument("--file", type=str, default=None, help="直喂单个 PDF/图片文件测速(不读队列不写库)")
    ap.add_argument("--scale", type=float, default=2.0, help="--file 模式渲染缩放(默认 2.0; 古籍用 3.0)")
    ap.add_argument("--max-pages", type=int, default=0, help="--file 模式最多处理页数(0=全部)")
    args = ap.parse_args()

    if args.bench:
        args.limit = args.limit or 10

    if args.file:
        if not os.path.exists(args.file):
            log.error(f"文件不存在: {args.file}")
            return
        ancient = args.scale >= 3.0
        log.info(f"=== pipe1 --file | {args.file} | scale={args.scale} ===")
        _bench_file(args.file, ancient=args.scale >= 3.0,
                    max_pages=args.max_pages or 0, target_pages=0)
        return

    if args.book_hash:
        b = db.get_book_by_hash(args.book_hash)
        if not b:
            log.info(f"找不到书 {args.book_hash}")
            return
        from db import dequeue as _dequeue
        # 通过 book_id 取队列行
        import sqlite3 as _sq
        _c = _sq.connect(config.DB_PATH)
        q = _c.execute("SELECT q.id AS qid, q.book_id, q.attempts, q.stage "
                       "FROM queue q JOIN books b ON b.id=q.book_id "
                       "WHERE b.hash=?", (args.book_hash,)).fetchone()
        _c.close()
        if not q or q[3] != 'ocr':
            log.info(f"书 {args.book_hash} 不在 ocr 队列")
            return
        books = [{'qid': q[0], 'book_id': q[1], 'attempts': q[2],
                  'hash': b['hash'], 'path': b['path'], 'ext': b['ext'],
                  'title': b.get('title') or b.get('filename'), 'filename': b.get('filename'),
                  'text_class': b.get('text_class')}]
    else:
        # 2026-10-01 页级断点: 取任务**之前**先清上一轮的未完成残留
        #   - 删除未完成书的台账(丢弃未完成的页)
        #   - 删除任何半成品 .txt(防御性; 正常只在整本完成时写)
        #   - 未完成书重新入队(从第 1 页重跑), 不占用 attempts 额度
        if checkpoint.ENABLED:
            try:
                _st = checkpoint.recover_stale(db, log=log)
                if _st["found"]:
                    log.warning(
                        "[ckpt] 启动清理: 丢弃 %d 本未完成(共 %d 页), 重新入队 %d 本"
                        % (_st["discarded_books"], _st["discarded_pages"], _st["requeued"]))
            except Exception as _e:
                log.error(f"[ckpt] 启动清理异常(不影响生产): {_e!r}")

        books = db.dequeue("ocr", limit=100000)
        if not books:
            log.info("队列为空")
            return
        if args.shard_mod > 1:
            before = len(books)
            books = [b for b in books
                     if b["book_id"] % args.shard_mod == args.shard_idx]
            log.info(f"shard {args.shard_idx}/{args.shard_mod}: "
                     f"{len(books)}/{before} 本 (book_id 分片)")
        if args.limit:
            books = books[:args.limit]

    log.info(f"=== pipe1 | limit={args.limit} | books={len(books)} ===")
    t0 = time.time()
    done, failed, pages = run_pipeline(books, args.limit)
    elapsed = time.time() - t0
    log.info(f"总耗时: {elapsed:.0f}s, 页数: {pages}, 页/s: {pages/elapsed:.2f}")


if __name__ == "__main__":
    main()

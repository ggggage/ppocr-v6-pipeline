# -*- coding: utf-8 -*-
"""
v6fp16_engine.py - PP-OCRv6 FP16 (onnxruntime CUDA EP) 整页 OCR 引擎
paddle 原生 FP16 在本机 V100(sm_70)+paddle3.x cu126 上内核损坏, 用 onnxruntime 实现真 FP16。
复用 paddleocr 2.9 的 ppocr 预处理/后处理工具, 推理换成 FP16 ONNX 会话。
"""
import os, sys, io
import numpy as np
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

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))

# 2026-09-29: 模型/词表路径支持环境变量覆盖(不设时=原默认, 零行为改动) —— 供远程节点把模型放本地盘。
DET_FP16 = os.environ.get('V6_DET_FP16_ONNX', os.path.join(_TOOLS_DIR, 'v6_fp16', 'inference_det_fp16.onnx'))
REC_FP16 = os.environ.get('V6_REC_FP16_ONNX', os.path.join(_TOOLS_DIR, 'v6_fp16', 'inference_rec_fp16.onnx'))

# 2026-09-08: 精度开关 V6_PRECISION=fp32 → 用 PaddleX 官方 FP32 ONNX(质量无差异, 速度更慢)。
# 默认 fp16(显存低速度快)。生产若需 FP32: 看门狗/启动器设环境变量。
DET_FP32 = os.environ.get('V6_DET_FP32_ONNX', os.path.join(PADDLEX, 'PP-OCRv6_medium_det_onnx', 'inference.onnx'))
REC_FP32 = os.environ.get('V6_REC_FP32_ONNX', os.path.join(PADDLEX, 'PP-OCRv6_medium_rec_onnx', 'inference.onnx'))
V6_FP32 = os.environ.get('V6_PRECISION', 'fp16').strip().lower() in ('fp32', 'f32', 'float32')
# 2026-11-09 (历史事故/历史事故，用户特许): det / rec 精度可分离。
#   V6_PRECISION 仍是"默认值"(两者都跟它)；V6_REC_PRECISION / V6_DET_PRECISION 可单独覆盖。
#   授权口径: "特许 fp16 的 rec 和 fp32 的 det 上产线"。
#   依据(64 页 CER 标尺 + 流水 + pad=exact):
#     det FP32 + rec FP32 3.023 页/s, CER_miss 0.2284 / bag 0.0457
#     det FP32 + rec FP16 4.538 页/s(+50.1%), CER_miss 0.2284 / bag 0.0457（60/64 页逐字相同）
#     det FP16 + rec FP32 2.943 页/s(-2.6%), CER_miss 0.2331（**损失全来自 det，且 det FP16 更慢**）
#   不设这两个 env 时行为与改动前完全一致。
_PREC_OVERRIDE = {
    'fp32': True, 'f32': True, 'float32': True,
    'fp16': False, 'f16': False, 'float16': False,
}


def _resolve_prec(name, default_is_fp32):
    v = os.environ.get(name, '').strip().lower()
    if v in _PREC_OVERRIDE:
        return _PREC_OVERRIDE[v]
    return default_is_fp32


V6_DET_FP32 = _resolve_prec('V6_DET_PRECISION', True)
V6_REC_FP32 = _resolve_prec('V6_REC_PRECISION', True)
DET_ONNX = DET_FP32 if V6_DET_FP32 else DET_FP16
REC_ONNX = REC_FP32 if V6_REC_FP32 else REC_FP16
# 2026-09-15 零精度提速: 设备端解码 —— rec 图尾接 ArgMax+ReduceMax, 只回传 idx[B,T]+val[B,T]
# (D2H 从 215MB/批 → 4.6KB/批, 免 CPU 端 5.4e7 元素 argmax; 实测文本逐字一致, 端到端 -26%)
# 稀疏批(n_real<=V6_ARGMAX_MIN_BATCH)仍走原始 logits 会话(argmax 在小批下反而慢)
REC_ARGMAX = os.environ.get('V6_REC_ARGMAX', '0') == '1'
ARGMAX_MIN_BATCH = int(os.environ.get('V6_ARGMAX_MIN_BATCH', '16'))
REC_ARGMAX_ONNX = os.environ.get('V6_REC_ARGMAX_ONNX', os.path.join(_TOOLS_DIR, 'v6_fp16',
                               'rec_fp32_argmax.onnx' if V6_REC_FP32 else 'rec_fp16_argmax.onnx'))

# 2026-09-09 B1/B2/B3 提速开关(零精度损失, 默认全关, 看门狗/测试设 env 启用):
#   V6_CUDA_GRAPH=1  CUDA Graph 捕获(固定形状, 打掉 launch 开销)
#   V6_BATCH_TIER=1  稀疏批档位化(<=8/<=16 补齐到 8/16 而非恒 24, 少补零白算)
#   V6_MAX_WS=1      cudnn_conv_use_max_workspace=1(本 ORT 构建仅接受 0/1)
V6_CUDA_GRAPH = os.environ.get('V6_CUDA_GRAPH', '0') == '1'
V6_BATCH_TIER = os.environ.get('V6_BATCH_TIER', '0') == '1'
# 2026-11-08 (历史事故): rec 输入张量的批维"补齐方式"。
#   tier (默认) = 旧行为: 补到 max_batch / 档位 8/16/max_batch
#   exact       = 补到 n_real（不再为空行付算力）
# 干净实测（64 页 / 50,918 GT 字 / 流水 depth 8 / FP32）：2.891 → 3.001 页/s = +3.8%，
# 且 64/64 页文本逐字不变、CER 完全一致（miss 0.2284 / bag 0.0457）。
# 默认 tier ⇒ 不设该 env 时行为与改动前一致；回滚只需把 env 改回 tier。
V6_REC_PAD = os.environ.get('V6_REC_PAD', 'tier').strip().lower()
# 2026-09-10 A/B: cuDNN 卷积算法搜索模式。默认(空)=ORT 默认(EXHAUSTIVE, 每个新形状搜索 7-25s);
# heuristic → 用 cuDNN 启发式直接选算法, 免逐形状长搜索(冷启动大幅缩短, 允许更多形状桶)。
V6_CUDNN_SEARCH = os.environ.get('V6_CUDNN_SEARCH', '').strip().lower()

# 2026-10-02 TensorRT 试验开关(默认全关 → 行为与改动前完全一致)。
#   V6_PROVIDER=trt   把 TensorrtExecutionProvider 放在 CUDA EP 之前(未覆盖的子图自动回落 CUDA)
#   V6_TRT_FP16=1     TRT 内部用 fp16 kernel(默认 1)
#   V6_TRT_WS_MB      TRT 工作空间上限 MB(默认 3072; P4 只有 8GB, 别给太大)
#   V6_TRT_CACHE      TRT 引擎缓存目录(默认 <工具目录>/../state/trt_cache)
#   V6_TRT_*_PROFILE  min|opt|max 形状, 冒号分隔的单输入 x
V6_PROVIDER = (os.environ.get('V6_PROVIDER', 'cuda') or 'cuda').strip().lower()
V6_TRT_FP16 = os.environ.get('V6_TRT_FP16', '1') == '1'
V6_TRT_WS_MB = int(os.environ.get('V6_TRT_WS_MB', '3072') or 3072)
V6_TRT_MIN_SUBGRAPH = int(os.environ.get('V6_TRT_MIN_SUBGRAPH', '3') or 3)
V6_TRT_HEUR = os.environ.get('V6_TRT_HEUR', '0') == '1'   # TRT>=8.6 已废弃, 默认不传
V6_TRT_CACHE = os.environ.get('V6_TRT_CACHE', '') or os.path.join(
    os.path.dirname(_TOOLS_DIR), 'state', 'trt_cache')
V6_TRT_DET_PROFILE = os.environ.get('V6_TRT_DET_PROFILE', '1x3x32x32|1x3x960x960|1x3x960x960')
V6_TRT_REC_PROFILE = os.environ.get('V6_TRT_REC_PROFILE', '1x3x48x32|24x3x48x512|24x3x48x960')
# 2026-10-02: TRT 只作用于哪一侧。'both'(默认) | 'det' | 'rec'
#   动机: rec 的输入形状逐批变化(B=8/16/24 × W=96..960), 实测让 TRT 端到端**慢 55%**
#   (建引擎 209s, GPU util 反而从 89% 掉到 75%), 而 det 在生产恒为 960x960 静态形状。
#   V6_TRT_SCOPE=det 可以只吃 det 的收益, 避开动态形状的执行上下文重建开销。
V6_TRT_SCOPE = (os.environ.get('V6_TRT_SCOPE', 'both') or 'both').strip().lower()


def _trt_profile_opt(spec):
    """把 'min|opt|max' 形状规格转成 ORT TRT EP 的 profile 选项(单输入 x)。"""
    parts = [p.strip() for p in (spec or '').split('|')]
    if len(parts) != 3:
        return None
    keys = ('trt_profile_min_shapes', 'trt_profile_opt_shapes', 'trt_profile_max_shapes')
    out = {}
    for k, p in zip(keys, parts):
        dims = [d.strip() for d in p.replace('X', 'x').split('x') if d.strip() != '']
        if not dims:
            return None
        out[k] = 'x:' + 'x'.join(dims)
    return out


def _trt_opts(profile_spec):
    prof = _trt_profile_opt(profile_spec)
    if not prof:
        return None
    # 2026-10-02: 缓存目录必须**先存在**。实测节点上 <node root>\state\trt_cache 不存在时,
    # TRT provider 初始化直接抛异常, 而 ORT 会**静默回落到 CUDA** —— 端到端测试因此白跑一轮,
    # 报告出来的"TRT 更慢"其实是 CUDA 的数字。这里主动建目录, 并在未生效时大声报错。
    try:
        os.makedirs(V6_TRT_CACHE, exist_ok=True)
    except Exception as _e:
        print(f'[v6] TRT cache dir create failed ({V6_TRT_CACHE}): {_e}', flush=True)
    o = {
        'trt_max_workspace_size': str(V6_TRT_WS_MB * 1048576),
        # ORT 1.19 的 TRT EP 只接受 'True'/'False'; 传 '1'/'0' 会让 provider **静默初始化失败**
        # 并回落到 CUDA(表现为"TRT 建引擎只需 0.2s", 实际根本没跑 TRT)。
        'trt_fp16_enable': 'True' if V6_TRT_FP16 else 'False',
        'trt_min_subgraph_size': str(V6_TRT_MIN_SUBGRAPH),
        'trt_engine_cache_enable': 'True',
        'trt_engine_cache_path': V6_TRT_CACHE,
    }
    if V6_TRT_HEUR:
        o['trt_build_heuristics_enable'] = 'True'
    o.update(prof)
    return o


def _cuda_providers(trt_profile=None):
    """CUDA EP + 可选 provider 选项; 选项解析失败时回退无选项构建。
    trt_profile 非空且 V6_PROVIDER=trt 时, 在 CUDA 之前插入 TensorRT EP。"""
    opts = {}
    if V6_CUDA_GRAPH:
        # 2026-11-09 历史事故 实测: 本机栈(ORT 1.19.2 CUDA EP + PP-OCRv6 动态形状模型)上
        # enable_cuda_graph=1 会在 **InferenceSession 构造阶段直接段错误**（exit 0xC0000005），
        # 是 native 崩溃，下面的 try/except 兜不住 ⇒ 进程直接死，不会 fallback。
        # 复现脚本: docs\OPERATIONS.md（卡在 step2→step3 之间）。
        # 因此这里只留通道并大声告警；真要用 CUDA Graph，必须先把模型导出成**全静态形状**再谈。
        print('[v6] WARNING: V6_CUDA_GRAPH=1 在本栈上已知会在 session 构造时段错误（历史事故），仅供实验',
              flush=True)
        opts['enable_cuda_graph'] = '1'
    if os.environ.get('V6_MAX_WS', '0') != '0':
        opts['cudnn_conv_use_max_workspace'] = '1'
    if V6_CUDNN_SEARCH in ('heuristic', 'heur', 'h'):
        opts['cudnn_conv_algo_search'] = 'HEURISTIC'
    elif V6_CUDNN_SEARCH in ('exhaustive', 'exh', 'e'):
        opts['cudnn_conv_algo_search'] = 'EXHAUSTIVE'
    # 2026-09-26 P4(8GB/WDDM) 适配: ORT 默认 arena_extend_strategy=kNextPowerOfTwo 会为
    # 大张量申请"向上取整"的巨块(实测 rec argmax 路径请求 1.72GB 单块 → 小卡直接失败)。
    # kSameAsRequested 只按实际尺寸取块, 避免巨块预分配(无数值影响)。
    if os.environ.get('V6_ARENA_SAME_REQ', '0') == '1':
        opts['arena_extend_strategy'] = 'kSameAsRequested'
    cuda = [('CUDAExecutionProvider', opts)] if opts else ['CUDAExecutionProvider']
    base = cuda + ['CPUExecutionProvider']
    if V6_PROVIDER == 'trt' and trt_profile:
        topts = _trt_opts(trt_profile)
        if topts:
            return [('TensorrtExecutionProvider', topts)] + base
    return base

# 2026-09-07: rec 批上限实验开关(默认 24, 可设 REC_MAX_BATCH=72 等)
REC_MAX_BATCH = int(os.environ.get("REC_MAX_BATCH", "24"))
REC_VOCAB = os.environ.get('V6_VOCAB', os.path.join(PADDLEX, 'v6_vocab.txt'))

# 2026-09-04 13:52: crop 常驻线程池大小(最少常驻)。
# 机器 20 核; 流水线另有 det_prep/det_post/rec_prep/rec_decode + 渲染进程共享 CPU,
# crop 池给 8 线程: 满载时即时并行, 空闲时保持最少 8 待命(消除每页新建池的抖动)。
CROP_POOL_WORKERS = 8
# 2026-10-03: 并行裁剪的**有界等待**上限(秒)。正常一页 ~180 框并行裁剪只需零点几秒,
# 给 20s 余量足够宽松; 超时即认为线程池已被污染(见 crop_boxes_par 注释), 退回串行。
# 置 0 可关闭该保护(退回旧的无限等 pool.map 行为, 仅用于对照)。
CROP_PAR_TIMEOUT_S = float(os.environ.get("V6_CROP_PAR_TIMEOUT_S", "20") or 20)


def _site_packages_candidates():
    """可能的 site-packages 目录。旧代码只用「引擎文件上两级的 ocr-v6-venv」这个硬编码相对路径,
    在主机(<pkg>\\tools)上算出来是 <pkg>\\.venv(不存在)
    → dirs 为空 → 实际什么都没加到 PATH(主机一直靠启动器手动加 capi)。这里改用运行解释器自己的
    site-packages 为准, 把旧路径保留为最后的兜底。"""
    cands = []
    try:
        import sysconfig
        cands.append(sysconfig.get_paths().get('purelib'))
    except Exception:
        pass
    try:
        import site
        cands.extend(list(site.getsitepackages() or []))
        cands.append(site.getusersitepackages())
    except Exception:
        pass
    cands.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              'ocr-v6-venv', 'Lib', 'site-packages'))
    seen, out = set(), []
    for c in cands:
        if c and c not in seen and os.path.isdir(c):
            seen.add(c)
            out.append(c)
    return out


def setup_dll_path():
    """把 onnxruntime CUDA/TensorRT 依赖目录加入 DLL 搜索路径(onnxruntime EP 必需)。
    顺序: TensorRT 库 → onnxruntime/capi(自带 cudnn/cublas) → pip 的 nvidia 分发包。
    capi 仍在 nvidia 之前, 保证不改动现有 CUDA 路径实际加载的 cuDNN/ cuBLAS。"""
    dirs = []
    seen = set()

    def _add(d):
        if d and os.path.isdir(d) and d not in seen:
            seen.add(d)
            dirs.append(d)

    for sp in _site_packages_candidates():
        for sub in ('tensorrt_libs', 'tensorrt_cu12_libs'):
            _add(os.path.join(sp, sub))
        _add(os.path.join(sp, 'onnxruntime', 'capi'))
        nv = os.path.join(sp, 'nvidia')
        if os.path.isdir(nv):
            for root, _, files in os.walk(nv):
                if any(f.endswith('.dll') for f in files):
                    _add(root)
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    os.environ['PATH'] = os.pathsep.join(dirs) + os.pathsep + os.environ.get('PATH', '')


class V6FP16Engine:
    def __init__(self, dynamic_shape=False):
        """dynamic_shape=True: 禁用 onnxruntime 内存复用(arena), 供 GPU 服务多形状输入使用
        (动态形状下默认 buffer 复用会 Shape mismatch, 如 {1,256,60,83}!={1,256,60,84})。"""
        setup_dll_path()
        import onnxruntime as ort
        so = ort.SessionOptions()
        # 2026-10-02: 动态形状 + ORT mem pattern 是两个互斥的东西(见本方法 docstring)。
        # V6_DET_BUCKET=1 会让 det 输入形状逐页变化, 此时**必须**关掉内存复用, 否则
        # 复用计划按旧形状布局缓冲 → 检测结果静默出错(实测漏检 ~90% 文本框)。
        if dynamic_shape or os.environ.get('V6_DYN_SHAPE', '0') == '1':
            so.enable_mem_pattern = False
            so.enable_cpu_mem_arena = False
        _trt_det = (V6_PROVIDER == 'trt') and (V6_TRT_SCOPE in ('both', 'det'))
        _trt_rec = (V6_PROVIDER == 'trt') and (V6_TRT_SCOPE in ('both', 'rec'))
        _prov_det = _cuda_providers(V6_TRT_DET_PROFILE if _trt_det else None)
        _prov_rec = _cuda_providers(V6_TRT_REC_PROFILE if _trt_rec else None)
        _prov = _prov_rec if _trt_rec else _prov_det
        try:
            self.sess_det = ort.InferenceSession(DET_ONNX, so, providers=_prov_det)
            self.sess_rec = ort.InferenceSession(REC_ONNX, so, providers=_prov_rec)
        except Exception as _e:
            # provider 选项失败(如 CUDA graph 不支持) → 回退无选项
            print(f'[v6] CUDA provider options failed ({_e}); fallback plain', flush=True)
            self.sess_det = ort.InferenceSession(DET_ONNX, so,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self.sess_rec = ort.InferenceSession(REC_ONNX, so,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        assert 'CUDAExecutionProvider' in self.sess_det.get_providers(), \
            f"CUDA EP not active: {self.sess_det.get_providers()}"
        # 2026-09-29: 启动自报精度与模型文件(回答「生产是否真在 FP32」时不用再猜)
        # 2026-11-09 历史事故: det/rec 可各自不同，逐项报出来
        print('[v6] PRECISION=det:%s rec:%s → det=%s rec=%s | providers=(%s)' % (
            'FP32' if V6_DET_FP32 else 'FP16',
            'FP32' if V6_REC_FP32 else 'FP16',
            os.path.basename(DET_ONNX), os.path.basename(REC_ONNX),
            ','.join(self.sess_det.get_providers())), flush=True)
        # 2026-11-08 历史事故: 自报补齐方式，避免"env 设了但没生效"这种静默失败无法从日志判断
        print('[v6] rec_pad=%s tier=%s' % (V6_REC_PAD, int(V6_BATCH_TIER)), flush=True)
        # 2026-10-02: TRT 试验时必须能从日志确认 TRT 真的生效(det/rec 可能各自回落到 CUDA)
        if V6_PROVIDER == 'trt':
            _det_trt = 'TensorrtExecutionProvider' in self.sess_det.get_providers()
            _rec_trt = 'TensorrtExecutionProvider' in self.sess_rec.get_providers()
            print('[v6] V6_PROVIDER=trt scope=%s fp16=%s ws=%dMB cache=%s | det=(%s) rec=(%s)' % (
                V6_TRT_SCOPE, V6_TRT_FP16, V6_TRT_WS_MB, V6_TRT_CACHE,
                ','.join(self.sess_det.get_providers()),
                ','.join(self.sess_rec.get_providers())), flush=True)
            if not _det_trt and not _rec_trt:
                print('[v6] *** TRT_EP_FAIL: V6_PROVIDER=trt 但两个会话都没有 TensorRT, '
                      'ORT 已静默回落到 CUDA —— 本次所有"TRT 性能"数字都无效 ***', flush=True)
        # 2026-09-15: 设备端解码会话(可选)
        self.sess_rec_argmax = None
        if REC_ARGMAX:
            try:
                self.sess_rec_argmax = ort.InferenceSession(REC_ARGMAX_ONNX, so, providers=_prov)
                print('[v6] rec argmax session ON (%s)' % os.path.basename(REC_ARGMAX_ONNX), flush=True)
            except Exception as _ea:
                print(f'[v6] argmax session failed ({_ea}); fallback plain rec', flush=True)
                self.sess_rec_argmax = None
        # 2026-09-01: det CPU 代偿会话(GPU 忙时 det 降级 CPU, 不阻塞 GPU rec 流水线)
        self.sess_det_cpu = None
        try:
            self.sess_det_cpu = ort.InferenceSession(
                DET_ONNX, providers=['CPUExecutionProvider'])
        except Exception:
            pass
        # det 预处理(与 PaddleX 一致)
        from paddleocr.ppocr.data import create_operators, transform
        self._transform = transform
        self.det_ops = create_operators([
            {"DetResizeForTest": {"limit_side_len": 960, "limit_type": "max"}},
            {"NormalizeImage": {"std": [0.229, 0.224, 0.225],
                                "mean": [0.485, 0.456, 0.406],
                                "scale": "1./255.", "order": "hwc"}},
            {"ToCHWImage": None},
            {"KeepKeys": {"keep_keys": ["image", "shape"]}},
        ])
        from paddleocr.ppocr.postprocess import DBPostProcess, CTCLabelDecode
        self.det_post = DBPostProcess(thresh=0.2, box_thresh=0.45,
                                      max_candidates=3000, unclip_ratio=1.4,
                                      use_dilation=False, score_mode="fast",
                                      box_type="quad")
        self.rec_post = CTCLabelDecode(character_dict_path=REC_VOCAB,
                                       use_space_char=True)
        # rec 预处理(RecResizeImg: 高48 宽<=320 左对齐补零, 0.5/0.5 归一化)
        from paddleocr.ppocr.data.imaug.rec_img_aug import resize_norm_img
        self._rec_norm = resize_norm_img
        # 2026-09-01: 动态批档位(避免小页补零浪费 GPU): 块数<=8 用批8, <=16 用批16, 否则批24
        self.REC_B = 24
        self._rec_warm = set()
        self._warm_rec_batches()
        # 2026-09-04 13:52: 常驻 crop 线程池(最少常驻 8 线程待命, 不随每页创建/销毁)。
        # 任务管理器观察 CPU 间歇单核满载: 每页新建 ThreadPoolExecutor(4线程)有创建开销+抖动,
        # 且线程数不够(crop 是 det_post 阶段卡点)。常驻池消除创建开销, 满载时即时扩容。
        from concurrent.futures import ThreadPoolExecutor as _TPE
        self._crop_pool = _TPE(max_workers=CROP_POOL_WORKERS, thread_name_prefix="crop")

    def close(self):
        """释放常驻线程池(进程退出时调用, 避免 daemon 线程残留)。"""
        try:
            self._crop_pool.shutdown(wait=False)
        except Exception:
            pass

    def _det_boxes(self, img):
        """det 检测: 返回文本框数组 [N,4,2]。"""
        data = self._transform({"image": img}, self.det_ops)
        image, shape_list = data[0], data[1]
        x = image[np.newaxis, :].astype(np.float32)
        prob = self.sess_det.run(None, {"x": x})[0]
        boxes = self.det_post({"maps": prob}, [shape_list])
        if isinstance(boxes, tuple):
            boxes = boxes[0]
        boxes = boxes[0]
        if isinstance(boxes, dict):
            boxes = boxes["points"]
        return np.asarray(boxes)

    def _warm_rec_batches(self):
        """预热各档 rec 批形状, 避免首个新形状触发 cuDNN 算法搜索(10-19s)。"""
        import time as _t
        W = 960
        dummy = np.zeros((48, 4, 3), dtype=np.uint8)
        for B in (8, 16, 24):
            norms = [self._rec_norm(dummy, [3, 48, W], padding=True)[0] for _ in range(B)]
            batch = np.stack(norms).astype(np.float32)
            try:
                self.sess_rec.run(None, {"x": batch})
                self._rec_warm.add(B)
            except Exception:
                pass
            _t.sleep(0.2)

    def _pick_rec_batch(self, n_crops):
        """按块数选档: 8/16/24。"""
        if n_crops <= 8:
            return 8
        if n_crops <= 16:
            return 16
        return 24

    @staticmethod
    def _ctc_decode_vec(logits, character, blank_idx=0):
        """向量化 CTC 解码: argmax -> 去 blank -> 相邻去重。
        顺序必须先去 blank 再合并重复(blank 分隔的相同字符不能合并)。
        logits: [B, T, C]. character: 字符表(list, 索引0=blank 占位).
        返回 (texts, confs)."""
        B, T, C = logits.shape
        idx = np.argmax(logits, axis=-1)          # [B, T]
        conf = np.max(logits, axis=-1)            # [B, T]
        nchar = len(character)
        texts, confs = [], []
        for b in range(B):
            seq = idx[b]
            cseq = conf[b]
            # 去掉 blank(0)
            nz = np.where(seq != blank_idx)[0]
            if len(nz) == 0:
                texts.append("")
                confs.append(0.0)
                continue
            s = seq[nz]
            c = cseq[nz]
            # 相邻去重(非 blank 序列上)
            keep = np.ones(len(s), dtype=bool)
            keep[1:] = s[1:] != s[:-1]
            s = s[keep]
            c = c[keep]
            chars = [character[int(i)] if 0 <= int(i) < nchar else "" for i in s]
            texts.append("".join(chars))
            confs.append(float(np.mean(c)))
        return texts, confs

    def _rec_texts(self, crops):
        """动态批 + 向量化解码。块数<=8用批8, <=16用批16, 否则批24。"""
        if not crops:
            return [], []
        from paddleocr.ppocr.data.imaug.rec_img_aug import resize_norm_img
        W = 960
        B = self._pick_rec_batch(len(crops))
        texts, confs = [], []
        for i in range(0, len(crops), B):
            chunk = crops[i:i + B]
            n_real = len(chunk)
            while len(chunk) < B:
                chunk.append(np.zeros((48, 4, 3), dtype=np.uint8))
            norms = [resize_norm_img(c, [3, 48, W], padding=True)[0] for c in chunk]
            batch = np.stack(norms).astype(np.float32)
            out = self.rec_infer(batch, n_real)
            t, c = self.rec_decode(out, n_real)
            texts.extend(t)
            confs.extend(c)
        return texts, confs

    def ocr_page(self, img_rgb):
        """整页 OCR(不切块)。img_rgb: HxWx3 uint8 RGB。返回 (文本列表, 置信度列表)。"""
        boxes = self._det_boxes(img_rgb)
        if len(boxes) == 0:
            return [], []
        from paddleocr.tools.infer.utility import get_rotate_crop_image
        crops = [get_rotate_crop_image(img_rgb, np.asarray(b, dtype=np.float32)) for b in boxes]
        texts, confs = self._rec_texts(crops)
        return texts, confs

    # ---- 流水线接口: 拆分 CPU/GPU 环节, 供 worker 内多线程重叠 ----
    def det_preprocess(self, img_rgb):
        """CPU: det 预处理。返回 (x_batch, shape_list)。"""
        data = self._transform({"image": img_rgb}, self.det_ops)
        image, shape_list = data[0], data[1]
        x = image[np.newaxis, :].astype(np.float32)
        return x, shape_list

    def det_infer(self, x):
        """GPU: det 推理。"""
        return self.sess_det.run(None, {"x": x})[0]

    def det_infer_cpu(self, x):
        """CPU 代偿: det 推理(降级路径, GPU 忙时用, 不占用 GPU)。"""
        if self.sess_det_cpu is None:
            return self.det_infer(x)
        return self.sess_det_cpu.run(None, {"x": x})[0]

    # ---- 2026-09-01 17:13: 集显 det 推理(Intel UHD 630 via OpenVINO GPU.0) ----
    # 集显慢(1.1-1.4s/页)但可并行分担 1/4 det 任务, 与独显 rec 推理流水线重叠。
    _igpu_compiled = None
    _igpu_lock = None

    def det_infer_igpu(self, x):
        """集显 det 推理(OpenVINO GPU.0)。延迟初始化; 失败回退 CPU/独显。"""
        if self._igpu_compiled is None:
            import threading as _th
            self._igpu_lock = _th.Lock()
            with self._igpu_lock:
                if self._igpu_compiled is None:
                    try:
                        import openvino as _ov
                        _core = _ov.Core()
                        _model = _ov.convert_model(DET_ONNX)  # 模块级常量
                        self._igpu_compiled = _core.compile_model(_model, 'GPU.0')
                        print('[v6] iGPU det engine ready (UHD630)', flush=True)
                    except Exception as e:
                        print(f'[v6] iGPU init FAIL, fallback: {e}', flush=True)
                        self._igpu_compiled = False
        if self._igpu_compiled is False:
            return self.det_infer(x)
        try:
            return self._igpu_compiled([x])[0]
        except Exception as e:
            print(f'[v6] iGPU run FAIL, fallback GPU: {e}', flush=True)
            return self.det_infer(x)

    def det_postprocess(self, prob, shape_list):
        """CPU: det 后处理 -> boxes [N,4,2]。"""
        boxes = self.det_post({"maps": prob}, [shape_list])
        if isinstance(boxes, tuple):
            boxes = boxes[0]
        boxes = boxes[0]
        if isinstance(boxes, dict):
            boxes = boxes["points"]
        return np.asarray(boxes)

    def crop_boxes(self, img_rgb, boxes):
        """CPU: 按框裁剪。"""
        if len(boxes) == 0:
            return []
        from paddleocr.tools.infer.utility import get_rotate_crop_image
        return [get_rotate_crop_image(img_rgb, np.asarray(b, dtype=np.float32)) for b in boxes]

    def crop_boxes_par(self, img_rgb, boxes, workers=None):
        """CPU 多线程并行裁剪: cv2(warpPerspective) 释放 GIL, 多线程可真正并行。
        det_post 阶段单核满载卡点时用(2026-09-03)。
        2026-09-04: 改用引擎级常驻线程池(self._crop_pool, 最少 CROP_POOL_WORKERS=8 线程
        常驻待命), 消除每页新建/销毁 ThreadPoolExecutor 的开销与 CPU 抖动。
        顺序保持与 boxes 一致。"""
        if len(boxes) == 0:
            return []
        from paddleocr.tools.infer.utility import get_rotate_crop_image
        pts = [np.asarray(b, dtype=np.float32) for b in boxes]
        n = len(pts)
        if n <= 1:
            return [get_rotate_crop_image(img_rgb, p) for p in pts]
        pool = getattr(self, '_crop_pool', None)
        if pool is None:
            # 兼容旧引擎实例(未初始化常驻池): 退化为串行
            return [get_rotate_crop_image(img_rgb, p) for p in pts]
        # ================= 2026-10-03 防"无声挂死" =================
        # 事故: 辞海第六版插图本(43306/43308)跑到 ~69% 处**整条收尾链停住** ——
        #   · entry 与 8 个 det_prep 已正常退出; det_post / rec_prep* / gpu_exec 永久阻塞
        #   · **没有任何 Python 异常或错误日志**(不是抛错, 是"卡住")
        #   · 一直等到书级 deadline(max(900, 2.5×页+300)≈2315s) 才 salvage; 缺口 ~31% 超阈值
        #     → 判失败重排 → 整本作废重跑, 实测每本白烧 ~40min、各失败 4 次
        # 已排除: 巨页/内存闸门(全页 1205×1654, 记账 20MB ≪ 8GB 预算);
        #         det 推理慢(806 页全扫: 中位 0.30s, 最大 0.61s, 无一页异常);
        #         屏障超时与渲染停摆日志(0 命中)。
        # 结论指向 det_post 里这一步: 常驻 ThreadPoolExecutor 的**工作线程若因原生崩溃
        #   而减少, Python 不会补线程**; 8 个全没之后 `pool.map` 会**永久阻塞**(不报错、
        #   不返回)。cv2 warpPerspective 在退化框(零面积/NaN 顶点)上崩溃即可造成。
        #   这同时解释了"停在哪一页会变"(需累积若干次崩溃)和"只有这一族书反复中招"
        #   (词典页 ~180 框, 每页都走并行路径)。
        # 对策: 并行路径改**有界等待**, 超时即退回**串行裁剪**并重建线程池。
        #   串行与并行结果**逐字节相同**(只是慢), 属纯 liveness 修复, 不改任何数值。
        from concurrent.futures import wait as _fwait
        from concurrent.futures import ThreadPoolExecutor as _TPE   # 本地导入: __init__ 里的 _TPE 是局部名
        try:
            fs = [pool.submit(get_rotate_crop_image, img_rgb, p) for p in pts]
            _done, _notdone = _fwait(fs, timeout=CROP_PAR_TIMEOUT_S)
            if not _notdone:
                return [f.result() for f in fs]
            for f in fs:
                f.cancel()
            print(f"[crop] 并行裁剪超时 {CROP_PAR_TIMEOUT_S:.0f}s (框数 {n}, "
                  f"疑似线程池被原生崩溃污染) → 串行重做并重建线程池",
                  file=sys.stderr, flush=True)
        except Exception as _e:
            print(f"[crop] 并行裁剪异常 {_e!r} (框数 {n}) → 串行重做并重建线程池",
                  file=sys.stderr, flush=True)
        try:
            pool.shutdown(wait=False)
        except Exception:
            pass
        try:
            self._crop_pool = _TPE(max_workers=CROP_POOL_WORKERS, thread_name_prefix="crop")
        except Exception:
            self._crop_pool = None
        return [get_rotate_crop_image(img_rgb, p) for p in pts]

    def rec_preprocess(self, crops):
        """CPU: rec 归一化 + 打包(动态批档位)。返回 (batch, n_real)。
        注意: crops 数量超过档位 B 时不会切分, 直接原样打包(可能 >24)。"""
        if not crops:
            return None, 0
        W = 960
        B = self._pick_rec_batch(len(crops))
        chunk = list(crops)
        n_real = len(chunk)
        while len(chunk) < B:
            chunk.append(np.zeros((48, 4, 3), dtype=np.uint8))
        norms = [self._rec_norm(c, [3, 48, W], padding=True)[0] for c in chunk]
        return np.stack(norms).astype(np.float32), n_real

    def rec_preprocess_chunked(self, crops, max_batch=None):
        """CPU: 把 crops 切成 ≤max_batch 的块, 每块固定补齐到批大小。
        V6_BATCH_TIER=1(2026-09-09 B2): 稀疏块只补到 8/16 档(<=8→8, <=16→16, 其余→max_batch),
        少补零白算; 档位形状需预热(pipe1 _warmup_shapes 同步)。
        宽度按批内最大块动态 pad 到 32 倍数(上限 960)。
        返回 [(batch, n_real, cur_W), ...]。pad 行解码时截断(logits[:n_real])。"""
        if max_batch is None:
            max_batch = REC_MAX_BATCH
        import math as _math
        if not crops:
            return []
        # 2026-09-26 P4(8GB) 适配: 宽度预算 —— logits 张量 ∝ B*T, T∝cur_w;
        # 实测 B=24&W=960 需 1.72GB 单块 → 8GB 卡必失败(BFC arena 无连续块)。
        # 仅当 B*cur_w 超预算时收窄批大小(不改变每块自身尺寸/归一化 → 不改识别语义)。
        _WB = int(os.environ.get("V6_REC_WBUDGET", "0") or 0)
        out = []
        _i = 0
        while _i < len(crops):
            _take = max_batch
            if _WB > 0 and _take > 1:
                _seg = crops[_i:_i + _take]
                _mw = 32
                for _c in _seg:
                    _h, _w = _c.shape[0], _c.shape[1]
                    if _h > 0:
                        _mw = max(_mw, int(_math.ceil(48 * _w / float(_h))))
                _cw = min(960, int(_math.ceil(_mw / 32.0)) * 32)
                if _take * _cw > _WB:
                    _take = max(1, _WB // _cw)
            chunk = list(crops[_i:_i + _take])
            _i += _take
            n_real = len(chunk)
            pad_b = max_batch
            if V6_BATCH_TIER:
                for _t in (8, 16, max_batch):
                    if n_real <= _t:
                        pad_b = _t
                        break
            if V6_REC_PAD == 'exact':
                pad_b = n_real          # 历史事故: 不给补零行付算力
            # 批内最大 resized_w (按 48 高等比)
            max_w = 32
            for c in chunk:
                h, w = c.shape[0], c.shape[1]
                if h > 0:
                    rw = int(_math.ceil(48 * w / float(h)))
                    max_w = max(max_w, rw)
            cur_w = min(960, int(_math.ceil(max_w / 32.0)) * 32)
            while len(chunk) < pad_b:
                chunk.append(np.zeros((48, 4, 3), dtype=np.uint8))
            # 2026-09-16 CPU 优化: 预分配批缓冲直接写入(省掉 np.stack + astype 两次整批拷贝/分配)
            buf = np.zeros((pad_b, 3, 48, cur_w), dtype=np.float32)
            for _ci, _c in enumerate(chunk):
                buf[_ci] = self._rec_norm(_c, [3, 48, cur_w], padding=True)[0]
            out.append((buf, n_real, cur_w))
        return out

    def rec_infer(self, batch, n_real=None):
        """GPU: rec 推理。argmax 会话返回 [idx,val]; 稀疏批(n_real<=阈值)走原始 logits 会话。"""
        use_am = (self.sess_rec_argmax is not None) and (n_real is None or n_real > ARGMAX_MIN_BATCH)
        sess = self.sess_rec_argmax if use_am else self.sess_rec
        out = sess.run(None, {"x": batch})
        return out if use_am else out[0]

    def rec_decode(self, logits, n_real):
        """CPU: CTC 解码。支持原始 logits [B,T,C] 或 (idx[B,T], val[B,T])。"""
        if isinstance(logits, (list, tuple)) and len(logits) == 2:
            return self._decode_argmax(logits, n_real)
        t, c = self._ctc_decode_vec(logits[:n_real], self.rec_post.character)
        return t, c

        t, c = self._ctc_decode_vec(logits[:n_real], self.rec_post.character)
        return t, c

    def rec_decode(self, logits, n_real):
        """CPU: CTC 解码(向量化, 兼容两种输入)。返回 (texts, confs)。"""
        if isinstance(logits, (list, tuple)) and len(logits) == 2:
            return self._decode_argmax(logits, n_real)
        t, c = self._ctc_decode_vec(logits[:n_real], self.rec_post.character)
        return t, c

    def _decode_argmax(self, out, n_real):
        """从 (idx,val) 直接解码(不经 argmax)。"""
        idx, val = out
        idx = idx[:n_real]
        val = val[:n_real]
        texts, confs = [], []
        nchar = len(self.rec_post.character)
        for b in range(idx.shape[0]):
            nz = np.where(idx[b] != 0)[0]
            if len(nz) == 0:
                texts.append("")
                confs.append(0.0)
                continue
            s = idx[b][nz]
            c = val[b][nz]
            keep = np.ones(len(s), dtype=bool)
            keep[1:] = s[1:] != s[:-1]
            s = s[keep]
            c = c[keep]
            texts.append("".join(self.rec_post.character[int(i)] if 0 <= int(i) < nchar else "" for i in s))
            confs.append(float(np.mean(c)))
        return texts, confs

    def page_pipeline(self, img_rgb):
        """串行版(供对照/单线程)。"""
        x, shape = self.det_preprocess(img_rgb)
        prob = self.det_infer(x)
        boxes = self.det_postprocess(prob, shape)
        crops = self.crop_boxes(img_rgb, boxes)
        batch, n = self.rec_preprocess(crops)
        if batch is None:
            return [], []
        logits = self.rec_infer(batch)
        return self.rec_decode(logits, n)


def load_vocab_from_yml(yml_path):
    import yaml
    with open(yml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    chars = cfg['PostProcess']['character_dict']
    with open(REC_VOCAB, 'w', encoding='utf-8') as f:
        for c in chars:
            f.write(c + '\n')
    print('vocab saved:', len(chars), 'chars')


if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    if not os.path.exists(REC_VOCAB):
        load_vocab_from_yml(os.environ.get('V6_REC_YML', os.path.join(PADDLEX, 'PP-OCRv6_medium_rec_onnx', 'inference.yml')))
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new('RGB', (1200, 400), 'white')
    d = ImageDraw.Draw(img)
    font = (ImageFont.truetype(FONT, 48) if FONT and os.path.exists(FONT) else ImageFont.load_default())
    d.text((60, 60), "知识库OCR测试", font=font, fill='black')
    d.text((60, 160), "PaddleOCR v6 FP16", font=font, fill='black')
    arr = np.asarray(img)
    eng = V6FP16Engine()
    import time
    t0 = time.time()
    texts, confs = eng.ocr_page(arr)
    print(f"synthetic: {time.time()-t0:.2f}s")
    for t, c in zip(texts, confs):
        print(f"  {t!r} {c:.3f}")

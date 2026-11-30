# 配置

所有配置都能用环境变量覆盖；脚本内只保留**包内相对默认值**，不写死任何绝对路径。

## 1. 路径

| 变量 | 默认 | 说明 |
|---|---|---|
| `KB_SRC` | `<pkg>\inbox` | 源目录（PDF/图片/文档） |
| `KB_DST` | `<pkg>\data` | 产物根（kb.db / ocr / text / _work） |
| `KB_DB` | `<KB_DST>\kb.db` | 数据库（可单独指） |
| `KB_TOOLS_DIR` | `<pkg>\tools` | 运维小工具 |
| `KB_SRC_DIR` | `<pkg>\src` | 流水线代码目录（看守器 `-cwd`） |
| `KB_VENV` / `KB_PY` | `<pkg>\.venv` | 运行流水线的解释器（建议 CUDA 版 onnxruntime） |
| `KB_MODELS` | `<pkg>\models` | 模型目录 |
| `KB_FONT` | 空 | 画框预览用字体；空则用 PIL 内置字体 |

## 2. 模型（引擎）

| 变量 | 默认 | 说明 |
|---|---|---|
| `V6_DET_FP32_ONNX` | `<models>\PP-OCRv6_medium_det_onnx\inference.onnx` | det |
| `V6_REC_FP32_ONNX` | `<models>\PP-OCRv6_medium_rec_onnx\inference.onnx` | rec 原模型 |
| `V6_REC_YML` | `<models>\PP-OCRv6_medium_rec_onnx\inference.yml` | 含字符表 |
| `V6_REC_ARGMAX_ONNX` | 空 | argmax 版 rec（强烈建议） |
| `V6_REC_ARGMAX` | `0` | `1` 启用 argmax 输出 |
| `V6_ARGMAX_MIN_BATCH` | `24` | 太小的一批仍走原模型（避免收益为负），生产设 `0` |
| `V6_PRECISION` | `fp32` | det 精度后缀 |
| `V6_REC_PRECISION` | `fp32` | rec 精度（生产用 `fp16`） |
| `V6_CUDNN_SEARCH` | `HEURISTIC` | **别设 EXHAUSTIVE**：每个新批宽都做算法搜索，5–10 s/次 |

## 3. 流水线

| 变量 | 默认 | 说明 |
|---|---|---|
| `V6_QUEUE_SCALE` | `1.0` | 全部队列容量的放大系数（生产用 1.25–1.4） |
| `V6_DET_PENDING_MAX` | `96` | GPU 线程持有的待 det 页数上限（生产 320） |
| `V6_REC_PENDING_MAX` | `64` | 待 rec 页数上限（生产 200） |
| `V6_CPU_STAGE_THREADS` | `8` | 每级 CPU 线程数 |
| `V6_RENDER_MAX_PX` | `5000` | 渲染长边像素上限（防巨页撑爆内存） |
| `V6_BIG_BOOK_PAGES` / `V6_BIG_BOOK_SCALE` | `1200` / `0.5` | 超过 N 页的书把队列深度打折 |
| `V6_PRERENDER_TAIL` | `400` | 预渲染下一本的触发余量（页） |
| `V6_SHORT_RETRY_MAX` | `2` | 整本缺页重跑上限 |
| `V6_RENDER_POOL` | `0` | 渲染独立进程池（默认关；我们实测没有收益） |
| `V6_ARENA_SAME_REQ` | `1` | ORT arena 策略 `kSameAsRequested` |
| `V6_QSTATS` | `0` | 每 5 s 打队列占用（排障用，生产开会刷日志） |

## 4. 看守器

| 变量 | 默认 | 说明 |
|---|---|---|
| `OCR_MEM_LIMIT_MB` | `24576` | 单进程 RSS 上限，超过即 `taskkill /T` |
| `KB_PY` | `<pkg>\.venv\Scripts\python.exe` | 看守器启动流水线用的解释器 |
| `ORT_CAPI` | 空 | onnxruntime 的 `capi` 目录；非空时前置进 PATH（解决 CUDA DLL 找不到） |

## 5. 一份可用的生产配置（V100-16GB）

```powershell
$env:KB_SRC = 'X:\books'
$env:KB_DST = 'X:\kb'
$env:V6_REC_PRECISION = 'fp16'
$env:V6_REC_ARGMAX = '1'
$env:V6_REC_ARGMAX_ONNX = 'X:\models\rec_fp16_argmax_v2.onnx'
$env:V6_ARGMAX_MIN_BATCH = '0'
$env:V6_CUDNN_SEARCH = 'heuristic'
$env:V6_QUEUE_SCALE = '1.4'
$env:V6_DET_PENDING_MAX = '320'
$env:V6_REC_PENDING_MAX = '200'
$env:V6_RENDER_MAX_PX = '5000'
$env:V6_PRERENDER_TAIL = '400'
$env:OCR_MEM_LIMIT_MB = '24576'
```

> 这些值不是拍脑袋：每一项背后都有一组 A/B 数据，见 [BENCHMARKS.md](BENCHMARKS.md)。
> 换机器（尤其换卡）后必须重测，**不要照抄**。

# 配置

所有项均可用环境变量覆盖；代码内只保留包内相对默认值。

## 1. 路径

| 变量 | 默认 | 说明 |
|---|---|---|
| `KB_SRC` | `<pkg>\inbox` | 源目录 |
| `KB_DST` | `<pkg>\data` | 产物根（kb.db / ocr / text / _work） |
| `KB_DB` | `<KB_DST>\kb.db` | 数据库，可单独指定 |
| `KB_TOOLS_DIR` | `<pkg>\tools` | 运维工具 |
| `KB_SRC_DIR` | `<pkg>\src` | 流水线代码目录（看守器 cwd） |
| `KB_VENV` / `KB_PY` | `<pkg>\.venv` | 运行解释器 |
| `KB_MODELS` | `<pkg>\models` | 模型目录 |
| `KB_FONT` | 空 | 预览字体；空则用 PIL 内置字体 |

## 2. 模型

| 变量 | 默认 | 说明 |
|---|---|---|
| `V6_DET_FP32_ONNX` | `<models>\PP-OCRv6_medium_det_onnx\inference.onnx` | det |
| `V6_REC_FP32_ONNX` | `<models>\PP-OCRv6_medium_rec_onnx\inference.onnx` | rec 原模型 |
| `V6_REC_YML` | `<models>\PP-OCRv6_medium_rec_onnx\inference.yml` | 字符表来源 |
| `V6_VOCAB` | `<models>\v6_vocab.txt` | 字符表（`scripts\make_vocab.py` 生成） |
| `V6_REC_ARGMAX_ONNX` | 空 | argmax 版 rec，建议启用 |
| `V6_REC_ARGMAX` | `0` | `1` 启用 argmax 输出 |
| `V6_ARGMAX_MIN_BATCH` | `24` | 小于该批仍走原模型；生产设 `0` |
| `V6_PRECISION` | `fp32` | det 精度后缀 |
| `V6_REC_PRECISION` | `fp32` | rec 精度；生产用 `fp16` |
| `V6_CUDNN_SEARCH` | `HEURISTIC` | 不要设 `EXHAUSTIVE` |

## 3. 流水线

| 变量 | 默认 | 生产 | 说明 |
|---|---|---|---|
| `V6_QUEUE_SCALE` | `1.0` | `1.4` | 全部队列容量放大系数 |
| `V6_DET_PENDING_MAX` | `96` | `320` | GPU 侧待 det 页数 |
| `V6_REC_PENDING_MAX` | `64` | `200` | 待 rec 页数 |
| `V6_CPU_STAGE_THREADS` | `8` | `8` | 每级 CPU 线程数 |
| `V6_RENDER_MAX_PX` | `5000` | `5000` | 渲染长边像素上限 |
| `V6_BIG_BOOK_PAGES` | `1200` | `1200` | 超此页数视为大书 |
| `V6_BIG_BOOK_SCALE` | `0.5` | `0.5` | 大书队列深度折扣 |
| `V6_PRERENDER_TAIL` | `400` | `400` | 预渲染下一本的触发余量（页） |
| `V6_SHORT_RETRY_MAX` | `2` | `2` | 整本缺页重跑上限 |
| `V6_RENDER_POOL` | `0` | `0` | 渲染进程池；实测无收益，默认关 |
| `V6_QSTATS` | `0` | `0` | 每 5 s 打队列占用，仅排障用 |

## 4. 看守器

| 变量 | 默认 | 说明 |
|---|---|---|
| `OCR_MEM_LIMIT_MB` | `24576` | 单进程 RSS 上限，超过即 `taskkill /T` |
| `KB_PY` | `<pkg>\.venv\Scripts\python.exe` | 启动流水线的解释器 |
| `ORT_CAPI` | 空 | onnxruntime `capi` 目录，非空时前置进 PATH |

## 5. 参考配置（V100-16GB）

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

换机器或换卡后需重新测定，不应直接沿用。

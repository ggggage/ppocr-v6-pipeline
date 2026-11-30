# ppocr-v6-pipeline

**Local batch OCR for very large PDF libraries — PP-OCRv6 + ONNX Runtime, runs entirely on one Windows machine with one NVIDIA GPU.**

No cloud, no API keys, nothing uploaded. Measured at **6.0–6.5 pages/s sustained** on a Tesla V100-16GB over a corpus of **20M+ pages**.

[中文说明](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) · [Configuration](docs/CONFIGURATION.md) · [Benchmarks](docs/BENCHMARKS.md) · [Operations](docs/OPERATIONS.md) · [Compliance](docs/COMPLIANCE.md)

> This repository contains **code only**. No books, no OCR text, no databases, no model weights.
> You download the models yourself (see [ATTRIBUTION.md](ATTRIBUTION.md)) and bring your own documents.

---

## Why this exists

OCR-ing one page is a 20-line script. OCR-ing a hundred thousand books without losing pages is a different problem. This pipeline exists to satisfy four boring, expensive guarantees:

1. **Never lose a page.** Every book is verified by page count against the PDF. If it comes up short, the book is re-queued and re-run — not silently accepted as half a book.
2. **Never stall silently.** Deadlocks, memory blow-ups and orphaned processes are detected and killed by a supervisor; a new run starts within seconds.
3. **Never idle between runs.** A finished batch used to sit idle for 108 seconds (median) waiting for a watchdog. It now restarts in 25–50 s.
4. **Never ship an unmeasured optimization.** Every change in this repo has an A/B number attached, including the ones that made things *worse* and were reverted.

These are not theoretical: each one cost a real incident during a 20M-page run. The incidents and the fixes are written into the code comments and `docs/TROUBLESHOOTING.md`.

## Pipeline

```
P0  stage0_scan.py    walk the source tree → SQLite `books` (hash de-dupe, page count, class)
P1  stage1_text.py    formats with extractable text (epub/docx/html/txt) → text/, done
P2  stage2_pipe1.py   everything else (PDF/images): render → detect → crop → recognise
      └ engine/v6fp16_engine.py   PP-OCRv6 det (FP32) + rec (FP16, argmax output), ONNX Runtime CUDA
```

P2 is a lock-free pipeline of bounded queues, not a page-by-page loop:

```
render(pool) → det preprocess → det (GPU) → postprocess → crop → rec preprocess → rec (GPU) → CTC decode → write
```

Details, thread counts and queue sizing: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
`runtime/ocr_supervisor.ps1` watches the pipeline: single-instance mutex, stall detection, memory watchdog,
duplicate-instance cleanup, fast restart between runs — see [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Quickstart (Windows)

```powershell
# 0) Prerequisites: Python 3.10+, NVIDIA driver + CUDA 12.x runtime
# 1) Install
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src\requirements.txt
.\.venv\Scripts\python.exe -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
#    ^ must print CUDAExecutionProvider. If it doesn't, it will run on CPU and feel broken.

# 2) Models (download yourself — see ATTRIBUTION.md)
#    models\PP-OCRv6_medium_det_onnx\inference.onnx
#    models\PP-OCRv6_medium_rec_onnx\inference.onnx
#    models\PP-OCRv6_medium_rec_onnx\inference.yml
#    models\v6_vocab.txt                ← python scripts\make_vocab.py
#    models\rec_fp16_argmax_v2.onnx     ← optional, ~2x on the rec stage

# 3) Your documents
#    inbox\      (or set KB_SRC to any folder)

# 4) Run
.\scripts\install.ps1                  # creates data\, checks deps and models
.\.venv\Scripts\python.exe src\stage0_scan.py
.\.venv\Scripts\python.exe src\stage1_text.py
.\.venv\Scripts\python.exe src\stage2_pipe1.py     # or leave it to the supervisor

# 5) Supervise (recommended for long runs)
powershell -ExecutionPolicy Bypass -File runtime\ocr_supervisor.ps1
```

Output layout:

```
data\
  kb.db                 SQLite: books / queue / chunks
  text\<xx>\<hash>.txt  text extracted directly (P1)
  ocr\<xx>\<hash>.txt   OCR output (P2)
  _work\logs\           run logs, health snapshot
```

## Measured performance

Hardware: Tesla V100-SXM2-16GB (sm_70), AMD EPYC 32c/64t, 96 GB RAM, Windows, ONNX Runtime 1.19.2 + CUDA EP.

| Metric | Value |
|---|---:|
| Sustained throughput (20M+ page corpus) | **6.0–6.5 pages/s** |
| Serial, single-threaded, no pipeline | 4.29 pages/s |
| GPU time per page | 138.9 ms (rec 95 / det 44) |
| GPU utilisation | 83% |
| Character throughput (stable metric) | ≈ 6,400 chars/s |
| Book-switch gap (median) | 0.6 ms |

⚠️ **Pages/s is a bad metric.** On the same machine and config we measured 10.7 pages/s on sparse pages and
1.2 pages/s on dense ones (383–1,784 chars per page). Compare char/s, or compare on the same book set.
Methodology, per-stage timings and the full list of accepted/rejected optimizations: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What's in the box

```
src\         P0/P1/P2 and the OCR engine (Python)
runtime\     supervisor and start/stop scripts (PowerShell 5.1, UTF-8 BOM required)
tools\       queue inspection, quarantine, demotion
docs\        architecture, configuration, benchmarks, operations, troubleshooting, compliance
benchmarks\  per-stage profiler and the measured results as JSON
scripts\     install, bench, vocabulary generation, privacy self-check
```

## Requirements and limits

- Windows + a single NVIDIA GPU is what has been tested. Linux and multi-GPU are unverified.
- Only P0–P2 (scan, extract text, OCR) is here. Embedding and indexing are not.
- The defensive code (page-count sentinel, retry policy, memory watchdog, start gate) is not over-engineering.
  Remove it and you will lose pages silently — see [docs/OPERATIONS.md](docs/OPERATIONS.md).

## License

Dual-licensed:

- **[AGPL-3.0](LICENSE)** — free. If you distribute this, or offer it as a network service, your derivative must be
  released under AGPL-3.0 as well (including §13, the network-interaction clause).
- **[Commercial license](LICENSE-COMMERCIAL.md)** — paid. For embedding in closed-source products, offering it as a
  service without publishing your source, or when company policy forbids copyleft dependencies.

Third-party components and model weights are **not** covered by this dual license — see [NOTICE](NOTICE) and [ATTRIBUTION.md](ATTRIBUTION.md).

Contributions require a signed [CLA](CLA-INDIVIDUAL.md); without it the project cannot be dual-licensed.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## Disclaimer

This repository ships no content and no model weights. Digitising copyrighted works may be restricted in your
jurisdiction; you are responsible for what you process. There is no DRM circumvention here, and none will be accepted.

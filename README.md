# PP-OCRv6 本地批量 OCR 生产线（P0→P2）

一套在 **单台 Windows + 单卡 NVIDIA GPU** 上把「一堆 PDF/图片 → 可检索文本库」跑完的本地流水线。
无云服务、无 API key、不上传任何文档。在 Tesla V100-16GB 上实测 **6.0–6.5 页/秒**持续吞吐
（2000 万页以上语料跑完的实测值，见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)）。

> 本仓库只包含**代码**：不含任何书籍、文本、数据库、日志或模型权重。
> 模型需自行下载（见 [ATTRIBUTION.md](ATTRIBUTION.md)），文档请自备。

---

## 1. 它解决什么问题

批量 OCR 的难点通常不在「识别一张图」，而在跑完 10 万本之后仍然正确：

1. **不丢页**：每本书处理完都要对页数（哨兵校验），少一页就重跑，而不是静默交半本。
2. **不停摆**：进程崩了、卡了、撑爆内存了，要能被发现并自动拉起。
3. **不空转**：一轮跑完到下一轮启动之间的等待要压到几十秒，而不是几分钟。
4. **可回滚**：任何优化都要能一键退回，并且退回到的是**验证过**的旧配置。

这套代码就是为这四条长出来的，代价是它比「pdf → OCR → txt」的脚本复杂得多。

## 2. 流水线

```
P0 stage0_scan.py     遍历源目录 → books 表（hash 去重、大小/页数/类别）
P1 stage1_text.py     可直接抽文本的格式（epub/docx/html/txt…）→ text/ + done
P2 stage2_pipe1.py    需要 OCR 的（PDF/图片）→ 渲染 → det → crop → rec → ocr/
   └ v6fp16_engine.py ONNX Runtime(CUDA) 引擎：PP-OCRv6 det(FP32) + rec(FP16, argmax 输出)
```

P2 内部是无锁流水线（每级一组线程 + 有界队列），不是「一页一页顺序跑」：

```
渲染(池) → det 预处理 → det(GPU) → 后处理 → 裁剪 → rec 预处理 → rec(GPU) → CTC 解码 → 落盘
```

详细结构、线程数与队列容量见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

运行时由 `runtime/ocr_supervisor.ps1` 看守：单实例互斥、卡死判定、内存看门狗、
重复实例清理、轮次之间快速重启（见 [docs/OPERATIONS.md](docs/OPERATIONS.md)）。

## 3. 快速开始（Windows）

```powershell
# 0) 前置：Python 3.10+、NVIDIA 驱动 + CUDA 12.x 运行库、git
# 1) 装依赖（建议虚拟环境）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src\requirements.txt
.\.venv\Scripts\python.exe -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"   # 必须看到 CUDAExecutionProvider

# 2) 放模型（见 ATTRIBUTION.md 的下载清单）
#    models\PP-OCRv6_medium_det_onnx\inference.onnx
#    models\PP-OCRv6_medium_rec_onnx\inference.onnx
#    models\PP-OCRv6_medium_rec_onnx\inference.yml
#    models\rec_fp16_argmax_v2.onnx       ← 可选但强烈建议：rec 阶段约 2 倍

# 3) 放文档
#    inbox\    ← 把 PDF/图片丢进来（或设 KB_SRC 指向你的目录）

# 4) 跑
.\scripts\install.ps1                 # 生成 data\ 目录与默认配置
.\.venv\Scripts\python.exe src\stage0_scan.py
.\.venv\Scripts\python.exe src\stage1_text.py
.\.venv\Scripts\python.exe src\stage2_pipe1.py    # 想常驻就交给 supervisor

# 5) 看守（可选但推荐）
powershell -ExecutionPolicy Bypass -File runtime\ocr_supervisor.ps1
```

产物布局：

```
data\
  kb.db                 SQLite：books / queue / chunks
  text\<xx>\<hash>.txt  P1 直接抽取的正文
  ocr\<xx>\<hash>.txt   P2 OCR 的正文
  _work\logs\           运行日志、健康快照
```

## 4. 实测性能（V100-16GB）

| 指标 | 数值 |
|---|---:|
| 持续吞吐（2000 万页以上语料） | **6.0–6.5 页/秒** |
| 单线程串行（无流水线） | 4.29 页/秒 |
| 每页 GPU 有效工时 | 138.9 ms（rec 95 / det 44） |
| GPU 利用率 | 83%（`nvidia-smi`） |
| 字符吞吐（稳定口径） | ≈ 6,400 字符/秒 |

⚠️ **页/秒不是机器产能**：同一台机器，版面稀疏的书 10.7 页/秒、密排书 1.2 页/秒都出现过
（字符/页从 383 到 1,784）。做横向比较请用字符/秒或同一批书，方法与陷阱见
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 5. 目录

```
src\         P0/P1/P2 与引擎（Python）
runtime\     看守器与启停脚本（PowerShell 5.1，UTF-8 BOM）
tools\       队列/隔离/降级等运维小工具
docs\        架构、配置、基准、运维、排错、去隐私说明
benchmarks\  分阶段计时脚本与实测结果
scripts\     安装与测速入口
```

## 6. 合规与免责

- 只做了 **P0–P2**（扫描、抽文本、OCR）。向量化/检索（P3/P4）不在本仓库。
- 面向 Windows + 单卡；Linux 与多卡没验证过。
- 代码里保留了大量**实战踩坑后的防御**（哨兵校验、重试策略、内存看门狗、启动闸门），
  这些不是过度设计，删掉会以「静默丢页」的形式报应——详见 [docs/OPERATIONS.md](docs/OPERATIONS.md)。
- 本包**不包含**任何模型权重、书籍、OCR 文本或数据库；模型只给下载与转换说明。
- 遵守你所在地区关于文本数字化与著作权的规定；本项目只提供工具，不提供内容，也不含任何 DRM 绕过手段。
- 完整的许可清单、分发边界与可复现性记录见 [docs/COMPLIANCE.md](docs/COMPLIANCE.md)。

## 7. 许可

本项目采用 **双许可**：

| 你的场景 | 用哪个 |
|---|---|
| 个人/研究/内部使用，或愿意把衍生作品也开源 | **[AGPL-3.0](LICENSE)**（免费） |
| 要并入闭源产品、要在不公开源码的前提下对外提供服务，或公司政策禁止 copyleft 依赖 | **[商业许可](LICENSE-COMMERCIAL.md)**（付费） |

要点：

- 默认许可是 AGPL-3.0：**分发或通过网络提供服务**时，衍生作品必须以 AGPL-3.0 提供完整源码（含 §13 远程交互条款）；
- 公司内部自用、不分发也不对外提供服务，不触发开源义务；
- 想闭源商用，请购买商业许可，不必遵守 AGPL；
- 第三方组件与模型（ONNX Runtime、PP-OCRv6、pypdfium2、OpenCV 等）**不在此双许可范围内**，见 [ATTRIBUTION.md](ATTRIBUTION.md)。

贡献前请先签 [CLA](CLA-INDIVIDUAL.md)：双许可在法务上要求维护者能对全部代码再许可，细则见 [CONTRIBUTING.md](CONTRIBUTING.md)。

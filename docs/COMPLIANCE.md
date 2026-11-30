# 合规性说明

本文档回答三类问题：**许可怎么算、什么没有被分发、用它能做什么不能做什么。**

---

## 1. 许可证清单（代码侧）

| 组件 | 许可 | 是否随本包分发 |
|---|---|---|
| 本仓库代码（`src/` `runtime/` `tools/` `scripts/` `benchmarks/`） | **MIT** | ✅ 是 |
| ONNX Runtime（`onnxruntime-gpu`） | MIT | ❌ 否（pip 安装） |
| PaddleOCR / PaddleX（`paddleocr` 运行时、PP-OCRv6 模型） | Apache-2.0 | ❌ 否（自行安装 / 下载） |
| pypdfium2（PDF 渲染） | Apache-2.0 / BSD-3（pdfium） | ❌ 否（pip 安装） |
| OpenCV（`opencv-python-headless`） | Apache-2.0 | ❌ 否（pip 安装） |
| NumPy | BSD-3 | ❌ 否 |
| Pillow | HPND | ❌ 否 |
| PyYAML | MIT | ❌ 否 |

> 模型许可**以 PaddleOCR 官方仓库与其模型卡为准**；本包只提供"从哪下、怎么转"的说明，
> 不复制、不修改、不再分发任何权重文件。详见 [ATTRIBUTION.md](../ATTRIBUTION.md)。

## 2. 本包**不**包含什么（可自证）

| 类别 | 状态 | 怎么验 |
|---|---|---|
| 模型权重（`.onnx` / `.pdmodel` / `.pdiparams`） | **0 个** | `Get-ChildItem -Recurse -Include *.onnx,*.pdmodel,*.pdiparams` 为空 |
| 书籍、扫描件、OCR 文本（`.pdf` `.png` `.jpg` `.txt` 语料） | **0 个** | 同上，且无 `data\` / `inbox\` 目录 |
| 数据库（`kb.db`）与日志 | **0 个** | 同上 |
| 运行历史、事故快照、书单 | **0 个** | 同上 |
| 遥测 / 后门 / 联网行为 | **无** | 全包 `grep`：无 `requests` / `urllib` / `socket` / 任何 `http(s)://` 调用 |

第 5 条可以现场复核：

```powershell
Get-ChildItem -Recurse -Include *.py,*.ps1 | Select-String -Pattern 'requests|urllib|socket\.|https?://'
```

## 3. 使用边界

**可以做**：对自己拥有或已获授权的文档做批量 OCR、建个人/机构内部检索库、离线研究。

**不可以做（也不在本包能力范围内）**：

1. 把受著作权保护的书籍 OCR 后**再分发**——这属于复制/发行，与本工具无关，但责任在使用者；
2. 规避技术保护措施（DRM/加密）：本包不含任何解密、破解、绕过机制；
3. 处理含有个人隐私的数据并对外披露——产物在本机，是否外传由使用者决定。

**免责**：作者不对使用本工具产生的任何法律后果负责；README 与 LICENSE 中均有同样声明。

## 4. 基准数据的口径

- 所有性能数字都是**同一台机器、同一批语料**的实测值，且已标注硬件（GPU 型号、CPU 核数、内存）；
- 语料规模对外表述统一为 **"2000 万页以上"**，不披露精确页数/本数与任何书目信息；
- `benchmarks/results-2026-11.json` 里汇总了每项优化的**收益与质量代价**（例如 det FP16 收益为负且精度下降 0.47pp 被拒绝），
  没有只报好的一面。

## 5. 复现性

| 环节 | 状态 |
|---|---|
| 代码语法（`ast`）、PowerShell 解析（BOM + `Parser`） | 全部通过 |
| `scripts/install.ps1` | 实跑通过 |
| 端到端（合成 2 页 PDF → det → rec → 落库） | 实跑通过 |
| **全新机器从零安装**（干净 venv + 重新下载模型） | **未验证**——按本文档走通后请补一条 "Verified on" |

> 我们不给"未跑过的东西"打勾：上表最后一行是空的，这是有意的。

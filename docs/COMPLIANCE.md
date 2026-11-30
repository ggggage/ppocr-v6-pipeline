# 合规

## 1. 许可

| 组件 | 许可 | 是否随本仓库分发 |
|---|---|---|
| 本仓库代码 | **AGPL-3.0**（或[商业许可](..\LICENSE-COMMERCIAL.md)） | 是 |
| ONNX Runtime | MIT | 否（pip） |
| PaddleOCR / PaddleX（含 PP-OCRv6 模型） | Apache-2.0 | 否（自行下载） |
| pypdfium2（pdfium） | Apache-2.0 / BSD-3 | 否（pip） |
| OpenCV | Apache-2.0 | 否（pip） |
| NumPy | BSD-3 | 否 |
| Pillow | HPND | 否 |
| PyYAML | MIT | 否 |

模型许可以 PaddleOCR 官方仓库及其模型卡为准。本仓库不复制、不修改、不再分发任何权重。

## 2. 不分发内容（可复核）

| 类别 | 状态 | 复核方式 |
|---|---|---|
| 模型权重（`.onnx` `.pdmodel` `.pdiparams`） | 无 | 按扩展名检索为空 |
| 书籍/扫描件/OCR 文本（`.pdf` `.png` `.txt` 语料） | 无 | 同上；且无 `data\` `inbox\` 目录 |
| 数据库（`kb.db`）与日志 | 无 | 同上 |
| 遥测与联网行为 | 无 | 全仓无 `requests` `urllib` `socket` `http(s)://` 调用 |

```powershell
Get-ChildItem -Recurse -Include *.py,*.ps1 | Select-String -Pattern 'requests|urllib|socket\.|https?://'
```

## 3. 使用边界

允许：对自有或已获授权的文档做批量 OCR、建立内部检索库、离线研究。

不允许：将受著作权保护的作品 OCR 后再分发；规避技术保护措施；处理他人个人数据并对外披露。

本仓库不含解密、破解或 DRM 绕过机制。

## 4. 基准数据口径

性能数据均标注硬件与语料规模；语料规模统一表述为"2000 万页以上"，不披露精确页数、书目或来源。
`benchmarks/results-2026-11.json` 同时记录每项优化的收益与质量代价，包含被否决项。

## 5. 复现状态

| 环节 | 状态 |
|---|---|
| 代码语法（`ast`）、PowerShell 解析（BOM + `Parser`） | 通过 |
| `scripts/install.ps1` | 实跑通过 |
| 端到端（合成 2 页 PDF → det → rec → 落库） | 实跑通过 |
| 全新机器从零安装（干净 venv + 重新下载模型） | 未验证 |

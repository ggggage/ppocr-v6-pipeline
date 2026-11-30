# 我拿一张 V100 跑完了 2000 万页 OCR，然后发现真正的敌人不是识别率

> [English](README.md) · [架构](docs/ARCHITECTURE.md) · [配置](docs/CONFIGURATION.md) · [基准](docs/BENCHMARKS.md) · [运维](docs/OPERATIONS.md) · [合规](docs/COMPLIANCE.md)
>
> 这个仓库只有代码。没有书、没有 OCR 文本、没有数据库、没有模型权重。
> 模型自己下（见 [ATTRIBUTION.md](ATTRIBUTION.md)），书自己准备。

---

## 先说结论

在一台 Windows + 单张 Tesla V100-16GB 上，这套流水线跑完 2000 万页以上，**持续 6.0–6.5 页/秒**，全程本地，不联网、不上传、不调 API。

数字不算炸裂，但它有个更值钱的性质：**跑完之后你敢相信结果**。

## 一开始我也以为难点是识别率

写个脚本，`pdf → 图 → OCR → txt`，二十行能跑通。第一页出来的时候确实很爽。

然后你把这本书交给它，跑 40 分钟，回来一看：405 页的书，收了 392 页。

少了 13 页。

没有任何报错。日志干干净净，进程正常退出，文件正常落盘。**它就那么安静地少给你 13 页。**

这就是整件事的分水岭。从那天起，这个项目要解决的不再是"认得准不准"，而是四件很无聊、但特别贵的事：

**一、不许少页。**
每本书跑完都要跟 PDF 的页数对账。对不上就重新排队、整本重跑。宁可多花 20% 机时，也不交半本书。

**二、不许假死。**
卡住、爆内存、留下孤儿进程，都得被看守器发现并杀掉。最离谱的一次，一条流水线僵在那里，日志还在刷，页数一动不动，GPU 空转七分钟——因为你只盯着"进程还在不在"。

**三、不许空转。**
一批书跑完，到下一批启动，中间原本要等 108 秒（中位数），最长 6169 秒。不是机器慢，是判活逻辑把"日志还新鲜"当成了"还在干活"。

**四、不许上没量过的优化。**
这条最反直觉。仓库里每一次性能改动都挂着 A/B 数据，**包括那些被我试出来更差、然后退回去的**。没有数字的优化，等于给自己埋雷。

## 流水线长什么样

```
P0  stage0_scan.py    扫目录 → SQLite（hash 去重、页数、类别）
P1  stage1_text.py    能直接抽文本的（epub/docx/html/txt）→ text/，完事
P2  stage2_pipe1.py   剩下的（PDF/图片）：渲染 → 检测 → 裁剪 → 识别
      └ engine/v6fp16_engine.py   PP-OCRv6 det(FP32) + rec(FP16, argmax 输出)
```

P2 不是"一页一页顺着跑"，是一串有界队列串起来的无锁流水线：

```
渲染(池) → det 预处理 → det(GPU) → 后处理 → 裁剪 → rec 预处理 → rec(GPU) → CTC 解码 → 落盘
```

为什么要给每一级都设队列上限？因为不设的话，某一级一慢，整本的页图就堆在内存里，最后 20 多 GB 被内存看门狗一枪打死。这事我们被打死过两次，最长一次丢了 117 页。

细节在 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。看守器 `runtime/ocr_supervisor.ps1` 负责单实例、卡死判定、内存看门狗、重复实例清理和轮次间快速重启，见 [docs/OPERATIONS.md](docs/OPERATIONS.md)。

## 怎么跑起来

```powershell
# 0) 前置：Python 3.10+、NVIDIA 驱动 + CUDA 12.x 运行库
# 1) 装依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src\requirements.txt
.\.venv\Scripts\python.exe -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
#    ^ 必须看到 CUDAExecutionProvider。看不到就会退回 CPU，慢到你怀疑人生。

# 2) 放模型（自己下，见 ATTRIBUTION.md）
#    models\PP-OCRv6_medium_det_onnx\inference.onnx
#    models\PP-OCRv6_medium_rec_onnx\inference.onnx
#    models\PP-OCRv6_medium_rec_onnx\inference.yml
#    models\v6_vocab.txt              ← python scripts\make_vocab.py
#    models\rec_fp16_argmax_v2.onnx   ← 可选，但 rec 阶段约 2 倍

# 3) 放书
#    inbox\   （或者设 KB_SRC 指到你自己的目录）

# 4) 跑
.\scripts\install.ps1
.\.venv\Scripts\python.exe src\stage0_scan.py
.\.venv\Scripts\python.exe src\stage1_text.py
.\.venv\Scripts\python.exe src\stage2_pipe1.py

# 5) 长时间跑就挂看守器
powershell -ExecutionPolicy Bypass -File runtime\ocr_supervisor.ps1
```

产物在 `data\`：`kb.db`（books/queue/chunks）、`text\<xx>\<hash>.txt`、`ocr\<xx>\<hash>.txt`、`_work\logs\`。

## 实测数据

机器：Tesla V100-SXM2-16GB（sm_70）、AMD EPYC 32c/64t、96 GB 内存、Windows、ONNX Runtime 1.19.2 + CUDA。

| 指标 | 数值 |
|---|---:|
| 持续吞吐（2000 万页以上） | **6.0–6.5 页/秒** |
| 关掉流水线、单线程 | 4.29 页/秒 |
| 每页 GPU 有效工时 | 138.9 ms（rec 95 / det 44） |
| GPU 利用率 | 83% |
| 字符吞吐 | 约 6,400 字符/秒 |
| 书间空窗（中位） | 0.6 ms |

**但请别把"页/秒"当真。**
同一台机器、同一份配置，稀疏版面能跑到 10.7 页/秒，密排页面只有 1.2 页/秒（字符/页从 383 到 1784 都出现过）。
要比就比字符/秒，或者固定同一批书比。

方法、分阶段耗时、以及"哪些优化被采纳、哪些被否掉"，全在 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 几个被否掉的优化（这部分可能比成功的更有用）

- **det 用 FP16**：快 2.6% 的相反数——更慢，而且精度掉 0.47 个百分点。直接否掉。
- **CUDA Graph**：+0.9%。启动间隙本来就不贵，贵的是批与批之间的等待。
- **渲染独立进程池**：0 收益，书间空窗反而从 1.5% 涨到 3.1%。做了两天，回滚。
- **rec 批从 24 加到 32**：0。2.02 ms/crop 就是平台。

真正值钱的是两个：**rec 换 FP16（+50%）**，和 **rec 输出改 argmax（约 2 倍）**——后者把每次 187 MB 的 logits 从显存搬回主机的动作整个去掉了。

## 仓库结构

```
src\          P0/P1/P2 与 OCR 引擎（Python）
runtime\      看守器与启停脚本（PowerShell 5.1，必须 UTF-8 BOM）
tools\        队列查询、隔离、降级
docs\         架构 / 配置 / 基准 / 运维 / 排错 / 合规
benchmarks\   分阶段计时脚本 + 实测结果 JSON
scripts\      安装、测速、字符表生成、发布前隐私自检
```

## 边界

- 只在 Windows + 单卡上验证过；Linux 和多卡没跑过。
- 只有 P0–P2（扫描、抽文本、OCR），向量化和检索不在这个仓库。
- 那些看起来"过度防御"的代码（页数哨兵、重试策略、内存看门狗、启动闸门）是真事故换来的。
  删了它，你会以"静默丢页"的形式遭报应，见 [docs/OPERATIONS.md](docs/OPERATIONS.md)。

## 许可

双许可：

- **[AGPL-3.0](LICENSE)** — 免费。你分发它、或者把它做成对外服务，衍生作品也必须以 AGPL-3.0 开源（含 §13 网络交互条款）。
- **[商业许可](LICENSE-COMMERCIAL.md)** — 付费。想塞进闭源产品、想不公开源码地对外服务、或者公司明令禁止 copyleft 依赖，走这条。

第三方组件和模型权重**不在**这个双许可范围内，见 [NOTICE](NOTICE) 与 [ATTRIBUTION.md](ATTRIBUTION.md)。

贡献需要先签 [CLA](CLA-INDIVIDUAL.md)——这不是客套，是双许可在法律上的必要条件。规则见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 一句免责

仓库里没有内容，也没有模型权重。把受版权保护的书数字化，在有些地区是有约束的——你处理什么，责任在你。
这里没有任何 DRM 绕过手段，以后也不会有。

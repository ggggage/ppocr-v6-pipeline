# 从零把这套 OCR 流水线跑起来（Windows + 一张 V100）

> [English](README.md) · [架构](docs/ARCHITECTURE.md) · [配置](docs/CONFIGURATION.md) · [基准](docs/BENCHMARKS.md) · [运维](docs/OPERATIONS.md) · [合规](docs/COMPLIANCE.md)
>
> 仓库里只有代码。没有书、没有识别结果、没有数据库、没有模型权重。
> 模型自己下（[ATTRIBUTION.md](ATTRIBUTION.md)），书自己准备。

---

## 先说清楚这是个什么东西

> 只记三件事也行：
> ① 模型不进仓库，自己下，`inference.yml` 里没有 vocab 就用 `scripts\make_vocab.py` 生成；
> ② 装完先验 `CUDAExecutionProvider`，没看到就是白装；
> ③ 跑完别只看进程，看哨兵——`expected` 和 `received` 对得上才算真跑完。

一句话：**把一柜子 PDF 变成能全文搜索的文本，全程本地，不联网、不上传、不调 API。**

本文这套配置在一张 Tesla V100-16GB 上跑完过 2000 万页以上，**持续 6.0–6.5 页/秒**。

听起来像个"脚本"，二十行也能跑通一页。但你真把一百本书塞进去跑一整夜，第二天回来会发现两件事：一是它少了页，二是它没告诉你少了页。

所以这套东西的本体不是"识别得准不准"，是**四个不丢人的前提**：不许少页、不许假死、不许空转、不许上没量过的优化。

下面按"装 → 放模型 → 跑 → 看结果"的顺序来，踩过的坑都写在对应位置。

## 准备工作

| 项 | 说明 |
|---|---|
| 系统 | Windows 10/11。Linux 理论上能跑，但我没验证过，出问题自己多查资料 |
| 显卡 | NVIDIA，显存 ≥ 8GB。本文用 V100-16GB；显存小就把队列调小（见 [CONFIGURATION.md](docs/CONFIGURATION.md)） |
| 驱动 | NVIDIA 驱动 + CUDA 12.x 运行库。**这一步没装对，后面全是白忙** |
| Python | 3.10+，建议单独建 venv，别污染系统环境 |
| 磁盘 | 产物（`kb.db` + 每本书一个 txt）比源文件小，但峰值会吃空间，留够 |
| 模型 | 自己下，约 130MB（det 59MB + rec 73MB） |
| 书 | 自己准备，丢 `inbox\` 或者设 `KB_SRC` 指过去 |

## 一、装依赖

开一个 PowerShell，在当前目录（就是这个 README 所在的目录）执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src\requirements.txt
```

装完别急着跑，先验一件事：

```powershell
.\.venv\Scripts\python.exe -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
```

**必须看到 `CUDAExecutionProvider`。**

看不到的话它不会报错，它会安静地用 CPU 跑——速度大概是 1/20，你会以为"这破玩意儿怎么这么慢"。这种情况八成是 `onnxruntime`（CPU 版）和 `onnxruntime-gpu` 装串了，或者 CUDA/cuDNN 版本对不上。

## 二、放模型

模型不进仓库（许可问题，见 [ATTRIBUTION.md](ATTRIBUTION.md)），自己下 PaddleOCR 官方的两个 onnx 包，解压成这个结构：

```
models\
  PP-OCRv6_medium_det_onnx\inference.onnx
  PP-OCRv6_medium_rec_onnx\inference.onnx
  PP-OCRv6_medium_rec_onnx\inference.yml
  v6_vocab.txt                    ← python scripts\make_vocab.py 生成
  rec_fp16_argmax_v2.onnx         ← 可选，但 rec 阶段约 2 倍，强烈建议
```

`v6_vocab.txt` 一定要有，从 `inference.yml` 里的 `character_dict` 抽出来就行，仓库里给了脚本：

```powershell
.\.venv\Scripts\python.exe scripts\make_vocab.py
```

至于那个 `rec_fp16_argmax_v2.onnx`——它是这套流水线里性价比最高的一项（把每次 187MB 的 logits 从显存搬回主机这个动作整个干掉）。转换方法和坑写在 [ATTRIBUTION.md](ATTRIBUTION.md) 里，注意**必须用 `onnxruntime.transformers` 的转换器**，`onnxconverter-common` 在这个图上能卡十几分钟。

跑之前顺手自检一下，能省掉很多"为什么它不动"：

```powershell
.\scripts\install.ps1
```

它会建目录、查解释器、查模型齐不齐。

## 三、第一次跑

三行命令，按顺序：

```powershell
.\.venv\Scripts\python.exe src\stage0_scan.py     # 扫目录入库（P0）
.\.venv\Scripts\python.exe src\stage1_text.py     # 能直抽文本的先抽掉（P1）
.\.venv\Scripts\python.exe src\stage2_pipe1.py    # 剩下的做 OCR（P2）
```

P0 只是遍历目录 + 数页数，几万本书也是几分钟的事。
P1 会把 epub/docx/html/txt 这类能直接抽正文的挑出来，**能直抽的一律不 OCR**——OCR 是最后手段。
P2 才是重头，PDF 和图片都在这里。

想长时间挂着跑，就交给看守器：

```powershell
powershell -ExecutionPolicy Bypass -File runtime\ocr_supervisor.ps1
```

它会保证单实例、卡死判定、内存超限杀掉、重复实例清理，以及**一轮跑完到下一轮启动之间别发呆**。想停：

```powershell
powershell -ExecutionPolicy Bypass -File runtime\stop-all.ps1
```

顺序很重要：**先杀看守器**，不然它三十秒内会把流水线拉回来，你会以为停不掉。

## 四、怎么知道它干得好不好

别盯着进程看，看两个东西。

第一个是健康快照（看守器每轮覆盖写一次）：

```powershell
Get-Content (Join-Path $env:KB_DST '_work\logs\pipeline-health.txt')
```

`page_stall_s` 一直涨就是卡住了；`log_age_s` 正常是几秒；`note` 会告诉你它认为自己在干嘛。

第二个是**页数哨兵**——每本书跑完都会打一行账：

```
[diag] book 12345 哨兵: expected=853 received=853 err=None
```

两个数字不相等，就是少了页。批量查一遍：

```powershell
Select-String -Path <logs>\pipe1-prod-*.log -Pattern '哨兵' |
  Where-Object { $_.Line -notmatch 'expected=(\d+) received=\1' }
```

少页不是删掉重来就完事——这套流水线的规矩是**自动重排、整本重跑**，重跑还少才按实收落库并打标，留给人处理。

## 五、实测数据

机器：Tesla V100-SXM2-16GB（sm_70）、AMD EPYC 32c/64t、96GB 内存、Windows、ONNX Runtime 1.19.2 + CUDA。

| 指标 | 数值 |
|---|---:|
| 持续吞吐（2000 万页以上） | **6.0–6.5 页/秒** |
| 关掉流水线、单线程 | 4.29 页/秒 |
| 每页 GPU 有效工时 | 138.9 ms（rec 95 / det 44） |
| GPU 利用率 | 83% |
| 字符吞吐 | 约 6,400 字符/秒 |
| 书间空窗（中位） | 0.6 ms |

**但"页/秒"这玩意别太当真。**
同一台机器、同一份配置，稀疏版面能蹦到 10.7 页/秒，密排页面掉到 1.2 页/秒（字符/页从 383 到 1784 都见过）。
要比就比字符/秒，或者固定同一批书比——不然你会得出"换个参数快了 80%"这种自欺欺人的结论。

分阶段耗时、测量纪律、"为什么带负载测出来的数不能用"，全在 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

## 六、几个被我否掉的优化（这段可能比成功的更有用）

- **det 用 FP16**：看着能省，实测慢 2.6%，精度还掉 0.47 个百分点。直接否。
- **CUDA Graph**：+0.9%。启动间隙本来就不贵，贵的是批与批之间的等待。
- **渲染独立进程池**：0 收益，书间空窗反而从 1.5% 涨到 3.1%。做了两天，回滚。
- **rec 批从 24 加到 32**：0。2.02 ms/crop 就是平台，再加大只是多占显存。

真正值钱的就两个：**rec 换 FP16（+50%）** 和 **rec 输出改 argmax（约 2 倍）**。

## 七、几个一定会遇到的现象

**第一页特别慢，二十秒。**
cudnn 在给新的 batch 宽度做算法搜索。确认 `V6_CUDNN_SEARCH=heuristic`；设成 EXHAUSTIVE 会每个新宽度都搜一遍，慢两个数量级。

**跑着跑着不动了，但日志还在刷。**
页面不再产出。这是"假死"，看守器的页数停滞检测就是干这个的。

**内存一路涨到二十多 GB 然后被杀。**
队列没上限，或者遇到超大页。看 `V6_RENDER_MAX_PX` 和 `V6_QUEUE_SCALE`。

**整库只剩一本书，pending 永远是 1。**
`books.status='pending'` 但 `queue` 表里没这行，看守器数到 0 就以为干完了。这是真事，排查方法在 [docs/OPERATIONS.md](docs/OPERATIONS.md) 第 6 节。

## 八、目录

```
src\          P0/P1/P2 与 OCR 引擎（Python）
runtime\      看守器与启停脚本（PowerShell 5.1，必须 UTF-8 BOM）
tools\        队列查询、隔离、降级
docs\         架构 / 配置 / 基准 / 运维 / 排错 / 合规
benchmarks\   分阶段计时脚本 + 实测结果 JSON
scripts\      安装、测速、字符表生成、发布前隐私自检
```

## 九、许可

双许可，二选一：

- **[AGPL-3.0](LICENSE)** —— 免费。你分发它、或者把它做成对外服务，衍生作品也必须以 AGPL-3.0 开源（含 §13 网络交互条款）。
- **[商业许可](LICENSE-COMMERCIAL.md)** —— 付费。想塞进闭源产品、想不公开源码地对外服务、或者公司明令禁止 copyleft 依赖，走这条。

第三方组件和模型权重**不在**双许可范围内，见 [NOTICE](NOTICE) 与 [ATTRIBUTION.md](ATTRIBUTION.md)。

想贡献代码，先签 [CLA](CLA-INDIVIDUAL.md)。这不是客套——双许可要求维护者能对全部代码再许可，没签的 PR 合不了。规则在 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 十、免责

仓库里没有内容，也没有模型权重。把受版权保护的书数字化，在有些地区是有约束的——你处理什么，责任在你。
这里没有任何 DRM 绕过手段，以后也不会有。

## 参考资料

- 本仓库的分阶段实测与方法：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- 出事怎么办：[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- 长期挂着跑：[docs/OPERATIONS.md](docs/OPERATIONS.md)
- 所有环境变量：[docs/CONFIGURATION.md](docs/CONFIGURATION.md)
- 许可与分发边界：[docs/COMPLIANCE.md](docs/COMPLIANCE.md)
- PaddleOCR / PP-OCRv6 官方模型库（模型下载与许可以其为准）

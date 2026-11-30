# 第三方组件与模型

## 1. 代码许可

本仓库代码：**MIT**，见 [LICENSE](LICENSE)。

## 2. 模型（**不随仓库分发**）

| 模型 | 来源 | 许可 |
|---|---|---|
| PP-OCRv6 medium det | PaddleOCR 官方（PaddleX / PaddleOCR 3.x 模型库） | Apache-2.0（以官方仓库为准） |
| PP-OCRv6 medium rec | 同上 | Apache-2.0 |

下载建议（官方发布包，解压后放到 `models\`）：

```
PP-OCRv6_medium_det_onnx_infer.tar
PP-OCRv6_medium_rec_onnx_infer.tar
```

目录应为：

```
models\
  PP-OCRv6_medium_det_onnx\inference.onnx
  PP-OCRv6_medium_rec_onnx\inference.onnx
  PP-OCRv6_medium_rec_onnx\inference.yml     ← 含字符表（18707 + 2）
  rec_fp16_argmax_v2.onnx                    ← 可选：自行转换（见下）
```

> 也可以直接指向 PaddleX 缓存目录：设 `KB_MODELS` 或 `V6_*_ONNX` 环境变量即可。

### 自己转 FP16 + argmax（推荐，rec 阶段约 2 倍）

```python
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

# 1) 先把 rec 的输出改成 argmax（去掉 187MB logits 的 D2H）
#    见 src/engine/v6fp16_engine.py 里对 argmax 输出的用法；
# 2) FP16 转换（注意必须 disable_shape_infer，否则这个图会让 shape 推断卡住）
m = onnx.load('models/PP-OCRv6_medium_rec_onnx/inference.onnx')
m16 = convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
onnx.save(m16, 'models/rec_fp16.onnx')
```

⚠️ `onnxconverter-common.convert_float_to_float16` 在这个图上会**卡住 >10 分钟**，
必须用 `onnxruntime.transformers` 的实现（约 0.3 秒）。

## 3. 运行时依赖

| 组件 | 版本（实测通过） | 许可 |
|---|---|---|
| Python | 3.10+ | PSF |
| onnxruntime-gpu | 1.19.2 | MIT |
| numpy | 1.24+ | BSD-3 |
| opencv-python-headless | 4.x | Apache-2.0 |
| pypdfium2 | 5.x | Apache-2.0 / BSD-3（pdfium） |
| PyYAML | 6.x | MIT |
| Pillow | 10.x | HPND |

## 4. 数据

本仓库**不含任何书籍、扫描件、OCR 文本、数据库或日志**。
`inbox\` 与 `data\` 只在你本机产生内容，已在 `.gitignore` 中排除。

使用本工具处理他人作品时，请自行确认你所在地区的著作权与合理使用规定。

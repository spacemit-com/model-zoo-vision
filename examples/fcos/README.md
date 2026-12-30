# FCOS 示例

目标检测示例：使用 FCOS ResNet-50-FPN 检测 COCO 类别，输出原图上的检测框、类别和分数。

## 1. 模型与权重

- **默认模型**：`fcos_r50.fp16.onnx`
- **可选模型**：`fcos_r50.onnx`（FP32），与默认模型共用一份配置，用 `--model-path` 切换。
- **默认测试图**：`~/.cache/assets/image/014_bus.jpg`

在仓库根目录下载资源：

```bash
bash examples/fcos/scripts/download_models.sh
bash scripts/download_assets.sh
```

模型保存在 `~/.cache/models/vision/fcos/`。下载脚本加 `--with-fp32` 可同时下载 FP32 模型；已有权重可直接用 `--model-path` 指定。

## 2. 配置文件说明（config/fcos.yaml）

| 配置项 | 含义 | 默认值 |
|--------|------|--------|
| `model_path` | ONNX 路径 | `~/.cache/models/vision/fcos/fcos_r50.fp16.onnx` |
| `test_image` | 默认测试图片 | `~/.cache/assets/image/014_bus.jpg` |
| `label_file_path` | 类别标签 | `assets/labels/coco.txt` |
| `default_params.conf_threshold` | 分数阈值 | `0.4` |
| `default_params.iou_threshold` | 同类 NMS 的 IoU 阈值 | `0.6` |
| `default_params.num_threads` | 推理线程数 | `8` |
| `default_params.providers` | 推理执行提供方 | `[SpaceMITExecutionProvider]` |

示例将图像等比缩放到 640×640 画布左上角，右侧或下方补齐。输出框还原为原图坐标，类别 ID 与仓库的 COCO 80 类标签一致。
需要用 CPU 对照时，将 `providers` 改为 `[CPUExecutionProvider]`；图像预处理始终在 CPU 上运行。

## 3. 命令行参数

- C++ 第一个参数是 YAML 配置路径；Python 使用 `--config`，默认读取 `config/fcos.yaml`。
- 两个示例均支持 `--model-path` 和 `--image`，分别覆盖默认权重和测试图。
- `--output` 指定输出图片路径，默认为 `fcos_result.jpg`。

## 4. 运行示例

**Python：** 安装包含 FCOS 的 `spacemit_vision` 包和 OpenCV，在仓库根目录运行：

```bash
python3 examples/fcos/python/fcos.py
python3 examples/fcos/python/fcos.py --image /path/to/image.jpg --output result.jpg
```

**C++：** 按仓库 README 编译示例，在 `build` 目录运行：

```bash
./examples/fcos ../examples/fcos/config/fcos.yaml
./examples/fcos ../examples/fcos/config/fcos.yaml \
  --model-path ~/.cache/models/vision/fcos/fcos_r50.onnx --output fcos_fp32.jpg
```

## 5. 故障排查

- **找不到模型或测试图**：运行上述下载命令，或通过 `--model-path`、`--image` 指定本地文件。
- **Python 无法加载 FCOS**：确认已安装当前构建的包和运行库。

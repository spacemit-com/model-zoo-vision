# YOLO26-OBB 示例

旋转目标检测示例：在航拍图像中检测船只、飞机、车辆等目标，输出类别、置信度和旋转框四个角点。

## 1. 模型与权重

- **默认模型**：`~/.cache/models/vision/yolo26_obb/yolo26n-obb.fp16.onnx`
- **可选模型**：`yolo26s-obb.fp16.onnx`、`yolo26m-obb.fp16.onnx`
- **默认测试图**：[Ultralytics 船只航拍图](https://docs.ultralytics.com/tasks/obb/#predict)，保存为 `~/.cache/assets/image/023_obb_boats.jpg`。

在仓库根目录下载：

```bash
bash examples/yolo26_obb/scripts/download_models.sh
bash scripts/download_assets.sh
```

模型脚本优先复用已缓存权重或仓库根目录下的同名模型文件。

## 2. 配置文件说明

`config/yolo26_obb.yaml` 使用 DOTA v1.0 的 15 类标签。默认置信度阈值 `0.25`，旋转框 NMS 的 ProbIoU 阈值 `0.45`，使用 8 线程的 SpaceMIT EP。使用 CPU 推理时，将 `providers` 改为 `[CPUExecutionProvider]`。

本示例支持固定输入 640×640、输出 `[1,20,8400]` 的导出权重。预处理保持宽高比居中填充；这批权重不是端到端无 NMS 导出，后处理仍按类别执行旋转框 NMS，并将角点还原到原图坐标。

## 3. 命令行参数

- C++ 第一个参数是配置文件路径；Python 用 `--config`，省略时使用 `config/yolo26_obb.yaml`。
- `--image`、`--model-path` 分别覆盖配置中的测试图片和模型。
- `--output` 指定标注图片路径，默认 `yolo26_obb_result.jpg`。

## 4. 运行示例

运行前按仓库 README 编译 C++ 示例。Python 需安装包含本模型的 `spacemit_vision` 包和 OpenCV。

**Python：** 在仓库根目录运行：

```bash
python examples/yolo26_obb/python/yolo26_obb.py
```

**C++：** 在 `build` 目录运行：

```bash
./examples/yolo26_obb ../examples/yolo26_obb/config/yolo26_obb.yaml
```

示例打印检测数量、类别名、置信度和四个角点，并保存标注图。C++ 使用 `vision::OrientedDetection::corners`，Python 使用结果的 `polygon`。角点为原图像素坐标，可能超出图像边界；`bbox`（Python 的 `x1/y1/x2/y2`）是旋转框的水平外接框。

## 5. 故障排查

- **模型未找到**：运行本示例的下载脚本，或用 `--model-path` 指定权重。
- **图片未找到**：运行 `bash scripts/download_assets.sh`，或用 `--image` 指定航拍图。

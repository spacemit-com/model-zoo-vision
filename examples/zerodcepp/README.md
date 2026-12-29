# Zero-DCE++ 示例

单图低照度增强示例。从暗光图像生成亮度更高的彩色图像，输出固定为 640×400。

## 1. 模型与权重

- **默认模型**：`zerodcepp_sdsd_distilled_400x640.q.onnx`（INT8 量化）
- **对照模型**：`zerodcepp_sdsd_distilled_400x640.onnx`（FP32）
- **默认测试图**：`~/.cache/assets/image/025_zerodcepp_lowlight.png`，来自模型部署包的 `MVI_0997_0001.png`。

在仓库根目录准备资源：

```bash
bash examples/zerodcepp/scripts/download_models.sh
bash scripts/download_assets.sh
```

权重保存到 `~/.cache/models/vision/zerodcepp/`。下载脚本加 `--with-fp32` 可同时下载对照模型。

## 2. 配置文件说明

`config/zerodcepp.yaml` 中的 `model_path` 和 `test_image` 分别指定权重和默认测试图。默认使用 8 线程 SpaceMIT EP；如需使用 CPU，将 `providers` 改为 `[CPUExecutionProvider]`。

不同尺寸的图像会直接缩放至 640×400，不保留宽高比；处理后的图像也保持这个尺寸，不会缩放回原图大小。

## 3. 命令行参数

- C++ 第一个参数为配置路径；Python 用 `--config`，默认加载 `config/zerodcepp.yaml`。
- `--image` 和 `--model-path` 分别覆盖配置中的测试图和权重。
- `--output` 指定输出图片，默认 `zerodcepp_result.png`。

## 4. 运行示例

运行前按仓库 README 编译 C++ 示例。Python 需安装包含此模型的 `spacemit_vision` 包和 OpenCV。

**Python：** 在仓库根目录运行：

```bash
python examples/zerodcepp/python/zerodcepp.py
python examples/zerodcepp/python/zerodcepp.py \
  --model-path ~/.cache/models/vision/zerodcepp/zerodcepp_sdsd_distilled_400x640.onnx \
  --output zerodcepp_fp32.png
```

**C++：** 在 `build` 目录运行：

```bash
./examples/zerodcepp ../examples/zerodcepp/config/zerodcepp.yaml
```

C++ 可从 `vision::ImageEnhancement::image` 读取结果。Python 从 `infer_image()` 的结果读取 `image`（`uint8` BGR 图像）。两端都可直接保存结果，不需要调用 `Draw()`。

## 5. 故障排查

- **找不到权重**：运行示例的模型下载脚本，或用 `--model-path` 指定本地权重。
- **找不到测试图**：运行 `bash scripts/download_assets.sh`，或用 `--image` 指定低照度图片。

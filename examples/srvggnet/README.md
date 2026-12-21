# SRVGGNet 示例

单图超分辨率示例：使用 SRVGGNet Compact（ch.22）将输入的宽和高各放大 2 倍，保存单通道图像。支持不同输入尺寸，不会先缩放到固定分辨率。

## 1. 模型与权重

- **默认权重**：`srvggnet_x2_f16_mse_ch22.simplified.q.onnx`（INT8 量化）
- **对照权重**：`srvggnet_x2_f16_mse_ch22.simplified.onnx`（FP32，文件名中的 `f16` 不代表 FP16 精度）
- **默认测试图**：`~/.cache/assets/image/024_srvggnet_gravel.png`，由 [scikit-image 的碎石图](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.gravel)（CC0）下采样至 256×256 得到，超分结果为 512×512。

在仓库根目录准备资源：

```bash
bash examples/srvggnet/scripts/download_models.sh
bash scripts/download_assets.sh
```

模型保存在 `~/.cache/models/vision/srvggnet/`。需要 FP32 对照时，执行 `bash examples/srvggnet/scripts/download_models.sh --with-fp32`，也可以用 `--model-path` 指定已有权重。

## 2. 配置文件说明

`config/srvggnet.yaml` 中的 `model_path` 和 `test_image` 分别指定权重及默认图片。默认使用 8 线程的 SpaceMIT EP；需要用 CPU 做参考时，将 `providers` 改为 `[CPUExecutionProvider]`。EP 上同一实例换输入分辨率时会重建推理会话，同尺寸输入继续复用。

灰度文件可以直接作为输入；彩色文件沿用原始管线，只使用 BGR 的第 0 通道（B），不做加权灰度转换，也不输出彩色图。

## 3. 命令行参数

- C++ 第一个参数为配置文件；Python 用 `--config`，默认使用 `config/srvggnet.yaml`。
- `--image` 和 `--model-path` 分别覆盖配置中的测试图片和模型。
- `--output` 指定保存路径，默认 `srvggnet_result.png`。比较两份模型的结果时，建议分别保存为 PNG，避免 JPEG 压缩影响像素对比。

## 4. 运行示例

运行前按仓库 README 编译 C++ 示例。Python 需安装与当前平台匹配的 `spacemit_vision` 包和 OpenCV。

**Python：** 在仓库根目录运行：

```bash
python examples/srvggnet/python/srvggnet.py
```

**C++：** 在 `build` 目录运行：

```bash
./examples/srvggnet ../examples/srvggnet/config/srvggnet.yaml
```

使用 FP32 权重对比时，两种示例都支持 `--model-path`。例如，从仓库根目录运行：

```bash
python examples/srvggnet/python/srvggnet.py \
  --model-path ~/.cache/models/vision/srvggnet/srvggnet_x2_f16_mse_ch22.simplified.onnx \
  --output srvggnet_fp32.png
```

C++ 的 `Infer()` 返回 `vision::SuperResolution::image`；Python 从 `infer_image()` 的唯一结果读取 `image`（二维 `uint8` 数组）。图像可直接保存，不需要调用 `Draw()`。

## 5. 故障排查

- **找不到权重**：运行模型下载脚本，或用 `--model-path` 指定本地权重。
- **找不到图片**：运行 `bash scripts/download_assets.sh`，或用 `--image` 指定输入。

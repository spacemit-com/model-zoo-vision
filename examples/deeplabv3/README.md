# DeepLabV3+ 示例

语义分割示例：使用 DeepLabV3+ MobileNetV3-Large 对图像中的 PASCAL VOC 类别进行分割，输出掩膜叠加图。

## 1. 模型与权重

- **默认模型文件**：`~/.cache/models/vision/deeplabv3/deeplabv3plus_mobilenetv3large.fp16.onnx`
- **下载**：在本示例目录执行 `bash scripts/download_models.sh`。已有本地权重时，可用 `--model-path` 指定文件。

**默认测试图**：`~/.cache/assets/image/006_test.jpg`。在仓库根目录执行以下命令下载测试资源：

```bash
bash scripts/download_assets.sh
```

输入图会直接缩放至 512×512，不加留边；输出掩膜还原为原图尺寸。
模型按 VOC 类别分割，每个出现的前景类别返回一张掩膜，不区分同类的多个实例，也不返回背景掩膜。
`score` 固定为 1，不代表置信度；通用 API 的置信度和 IoU 阈值不影响分割结果。

## 2. 配置文件说明（config/deeplabv3.yaml）

| 配置项 | 含义 | 默认或示例 |
|--------|------|------------|
| `model_path` | ONNX 路径 | `~/.cache/models/vision/deeplabv3/deeplabv3plus_mobilenetv3large.fp16.onnx` |
| `test_image` | 默认图片 | `~/.cache/assets/image/006_test.jpg` |
| `label_file_path` | 类别标签 | `assets/labels/voc.txt` |
| `default_params.num_threads` | 推理线程数 | `8` |
| `default_params.providers` | 执行提供方 | `[SpaceMITExecutionProvider]` |

需要使用 CPU 推理时，将 `default_params.providers` 改为 `[CPUExecutionProvider]`。
图像预处理始终在 CPU 上执行。

## 3. 命令行 / API 参数（与本模块相关）

**Python 示例**（`python/deeplabv3.py`）：

| 参数 | 说明 | 默认 |
|------|------|------|
| `--config` | 配置文件 | 示例内的 `config/deeplabv3.yaml` |
| `--model-path` | 覆盖模型路径 | 无 |
| `--image` | 输入图片 | YAML 中的 `test_image` |
| `--output` | 输出图片 | `deeplabv3_result.jpg` |

**C++ 示例**：第一个参数为配置文件路径，可选 `--model-path`、`--image`、`--output` 和 `--help`。
两种示例均通过公共服务完成推理和绘图，保存的是叠加图。

## 4. 运行示例

**Python：** 按仓库 README 安装包含此模型的 `spacemit_vision` 包和 OpenCV。从仓库根目录运行：

```bash
python3 examples/deeplabv3/python/deeplabv3.py
```

**C++：** 按仓库 README 构建并启用 examples，在仓库的 `build/` 目录执行：

```bash
./examples/deeplabv3 ../examples/deeplabv3/config/deeplabv3.yaml
```

自定义图片时添加 `--image /path/to/image.jpg`。只传配置即可使用默认图片，
输出保存在当前工作目录。

## 5. 故障排查

- **模型未找到**：运行模型下载脚本，或用 `--model-path` 指向本地模型。
- **测试图片未找到**：执行仓库根目录下的 `bash scripts/download_assets.sh`，或指定 `--image`。
- **Python 无法找到模型类**：确认安装的是包含 DeepLabV3 的新版原生扩展和运行库。
- **没有前景掩膜**：图中没有预测到前景时，示例会保存原图。

# DINOv2 示例

图像特征提取示例：使用 DINOv2 ViT-S/14 提取全局特征，并比较两张图片的余弦相似度，可用于图像检索与相似图片匹配。

## 1. 模型与权重

- **模型类型**：图像 embedding（DINOv2 ViT-S/14）。
- **默认模型文件**：`~/.cache/models/vision/dinov2/dinov2_vits14.fp16.onnx`，与配置中的 `model_path` 一致。
- **下载**：在仓库根目录执行：

```bash
bash examples/dinov2/scripts/download_models.sh
```

脚本会从模型服务器下载权重到上述缓存路径；已有模型文件时会跳过下载。

**测试图片**：默认使用 `~/.cache/assets/image/007_dog.jpg` 和 `~/.cache/assets/image/006_test.jpg`。资源尚未下载时，在仓库根目录执行：

```bash
bash scripts/download_assets.sh
```

## 2. 配置文件说明（config/dinov2.yaml）

| 配置项 | 含义 | 默认值 |
|--------|------|--------|
| `model_path` | ONNX 模型路径 | `~/.cache/models/vision/dinov2/dinov2_vits14.fp16.onnx` |
| `test_image` | 默认第一张图片 | `~/.cache/assets/image/007_dog.jpg` |
| `test_image2` | 默认第二张图片；删除此字段可仅提取第一张图片的特征 | `~/.cache/assets/image/006_test.jpg` |
| `default_params.num_threads` | 推理线程数 | `8` |
| `default_params.providers` | 执行提供方，使用单元素列表 | `[SpaceMITExecutionProvider]` |
| `default_params.preprocess.backend` | 图像预处理后端 | `cpu` |

### 输入与输出说明

- 输入为普通 BGR 图片，预处理等比例缩放短边到 256，中心裁剪到 224×224，再转换为 RGB 并按 ImageNet 均值、标准差归一化。缩放采用与官方 Pillow 路径兼容的抗锯齿双三次插值。
- 返回 384 维、L2 归一化的全局 CLS 特征。ONNX 中的 patch 特征不通过本示例返回。
- 模型不包含分类或分割任务头，不输出类别、检测框或掩码，也不提供画图功能。
- 余弦相似度范围为 `[-1, 1]`，数值越大表示全局特征越相近，不是匹配概率；是否视为同一目标应结合实际数据确定。
- 当前采用专用 CPU 预处理；`providers` 选择的是模型推理后端，与预处理后端独立。

## 3. 命令行 / API 参数

| 参数 | 说明 |
|------|------|
| `--image <path>` | 覆盖第一张图片 |
| `--image2 <path>` | 覆盖第二张图片 |
| `--model-path <path>` | 覆盖配置中的模型路径 |

C++ 第一个参数是配置文件路径；Python 使用 `--config`，默认指向本示例配置。

Python 可通过统一接口获取完整特征向量：

```python
status, embedding = service.infer_embedding(image)
similarity = VisionServiceNative.embedding_similarity(embedding1, embedding2)
```

## 4. 运行示例

运行前需按仓库 README 编译 C++ 示例。Python 示例需安装与当前平台及 Python 版本匹配的 `spacemit_vision` 包。

**Python：** 在仓库根目录运行：

```bash
python examples/dinov2/python/dinov2.py --config examples/dinov2/config/dinov2.yaml
python examples/dinov2/python/dinov2.py --config examples/dinov2/config/dinov2.yaml \
    --image /path/to/image1.jpg --image2 /path/to/image2.jpg
```

**C++：** 在 `build` 目录运行：

```bash
./examples/dinov2 ../examples/dinov2/config/dinov2.yaml
./examples/dinov2 ../examples/dinov2/config/dinov2.yaml \
    --image /path/to/image1.jpg --image2 /path/to/image2.jpg
```

程序打印特征维度、L2 范数、前 8 个分量；有第二张图片时，还打印余弦相似度，不保存结果图片。

## 5. 故障排查

- **模型未找到**：执行 `bash examples/dinov2/scripts/download_models.sh`，或使用 `--model-path` 指向现有模型。
- **图片未找到**：执行 `bash scripts/download_assets.sh`，或通过 `--image`、`--image2` 指定图片。
- **模型契约不匹配**：本示例对应 224×224 输入、CLS 与 patch 双输出的 `dinov2_vits14.fp16.onnx`；分类头、其他输入尺寸或不同导出格式不能直接替换。
- **不支持硬件预处理**：保留 `default_params.preprocess.backend: cpu`；不要将推理 EP 与图像预处理后端混淆。

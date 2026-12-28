# 基准模型速查

[图像分类](#图像分类) · [目标跟踪](#目标跟踪) · [特征匹配](#特征匹配) · [人脸识别](#人脸识别) · [情绪识别](#情绪识别) · [目标检测](#目标检测) · [姿态与动作](#姿态与动作) · [图像分割](#图像分割) · [深度估计](#深度估计) · [视觉编码器](#视觉编码器) · [语音](#语音) · [自然语言理解](#自然语言理解)

[用例入口](ci_test_spacemit_ort_cases.json)及 9 个分片共登记 **80 个模型或独立组件**，对应 158 个模型 ID。同一模型的不同精度只列一次。同名模型按任务区分，Fun-ASR、Qwen3-ASR 和 Zipformer 按组件分别统计。

- **查来源**　点击模型名查看上游模型页、项目或论文。Emotion LSTM 仅能追溯到入库记录。另有 24 项附 **ONNX** 下载链接，已核对内部模型仓库的文件大小与 SHA-1 标识。上游架构相同的权重可能不同，具体导出版本以[模型清单](../manifests/models.sha256.json)的摘要为准。
- **查用例**　目录名链接到 JSON 分片中该模型的首条定义。跨分片的模型附有第二个链接。输入输出按 ONNX 轴顺序书写，图像通常为 `[批量,通道,高,宽]`，简写尺寸为高 × 宽。
- **读数值**　M 表示百万个参数，计算量以 GFLOPs 为单位（1 GFLOP = 10⁹ 次浮点运算）。一次乘加计 2 FLOPs。两列均为本库单个 ONNX 的估算值，[统计口径](#统计口径)列出计入的算子和动态输入长度。

## 图像分类

以下 25 个模型位于 `classification/`，都接收单张三通道图像。除表中标注的例外，类别分数的形状为 `[1,1000]`。分数是否经过 Softmax 取决于具体导出图。

### 残差网络与多分支网络

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入尺寸 | 结构和输出特点 |
|---|---|---:|---:|---|---|
| [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/resnet18/resnet18.onnx) | [`resnet18`](ci_test_spacemit_ort_cases.0.json#L719) | 11.68 | 3.63 | 224 × 224 | 8 个残差块，主分支使用两层 3 × 3 卷积。 |
| [ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/resnet50/resnet50.onnx) | [`resnet50`](ci_test_spacemit_ort_cases.0.json#L4) | 25.53 | 8.18 | 224 × 224 | 16 个瓶颈块，使用 1 × 1 卷积调整通道数，3 × 3 卷积提取空间特征。 |
| [ResNeXt-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnext50_32x4d.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/resnext50/resnext50.onnx) | [`resnext50`](ci_test_spacemit_ort_cases.2.json#L198) | 24.99 | 8.46 | 224 × 224 | 瓶颈块中的 3 × 3 卷积分为 32 组。 |
| [SE-ResNet-50](https://github.com/hujie-frank/SENet) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/seresnet50/seresnet50.onnx) | [`seresnet50`](ci_test_spacemit_ort_cases.3.json#L489) | 28.06 | 8.18 | 224 × 224 | 通过全局池化和 Sigmoid 生成通道权重，再对残差分支的特征逐通道缩放。 |
| [RepVGG](https://github.com/DingXiaoH/RepVGG) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/repvgg/repvgg.onnx) | [`repvgg`](ci_test_spacemit_ort_cases.1.json#L1995)、[分片 2](ci_test_spacemit_ort_cases.2.json#L4) | 8.31 | 2.72 | 224 × 224 | 部署图以连续的 3 × 3 卷积为主，末端输出分类概率。 |
| [Inception V1](https://github.com/tensorflow/models/blob/master/research/slim/nets/inception_v1.py) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/inception_v1/inception_v1.onnx) | [`inception_v1`](ci_test_spacemit_ort_cases.1.json#L630) | 7.00 | 2.86 | 224 × 224 | 不同感受野的分支沿通道拼接，末端使用 Softmax。 |
| [Inception V3](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.inception_v3.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/inception_v3/inception_v3.onnx) | [`inception_v3`](ci_test_spacemit_ort_cases.1.json#L1212) | 23.82 | 11.43 | 299 × 299 | 使用非对称卷积分解较大的卷积核，多分支结果拼接后进入分类头。 |
| [Inception-ResNet V2](https://github.com/tensorflow/models/blob/master/research/slim/nets/inception_resnet_v2.py) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/inception_resnet_v2/inception_resnet_v2.onnx) | [`inception_resnet_v2`](ci_test_spacemit_ort_cases.1.json#L921) | 55.81 | 26.31 | 299 × 299 | 先拼接 Inception 分支，再将投影后的特征与残差相加。 |
| [SqueezeNet 1.0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.squeezenet1_0.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/squeezenet1.0/squeezenet1.0.onnx) | [`squeezenet1.0`](ci_test_spacemit_ort_cases.2.json#L1653) | 1.24 | 0.698 | 224 × 224 | Fire 模块先压缩通道再并行扩展。输出 `[1,1000,1,1]`，保留两个空间维度。 |
| [SqueezeNet 1.1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.squeezenet1_1.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/squeezenet1.1/squeezenet1.1.onnx) | [`squeezenet1.1`](ci_test_spacemit_ort_cases.3.json#L4) | 1.24 | 0.698 | 224 × 224 | 同样使用 Fire 模块，分类头将结果展平为 `[1,1000]`。 |

### 轻量卷积网络

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入尺寸 | 结构和输出特点 |
|---|---|---:|---:|---|---|
| [MobileNet V1](https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet_v1.md) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/mobilenet_v1/mobilenet_v1.onnx) | [`mobilenet_v1`](ci_test_spacemit_ort_cases.0.json#L1256) | 4.22 | 1.14 | 224 × 224 | 深度卷积与逐点卷积交替。当前模型输出 `[1,1001]`，读取类别表时需核对索引。 |
| [MobileNet V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/mobilenet_v2/mobilenet_v2.onnx) | [`mobilenet_v2`](ci_test_spacemit_ort_cases.0.json#L1803) | 3.49 | 0.602 | 224 × 224 | 倒残差块先扩展通道，再做深度卷积和线性投影。 |
| [MobileNet V3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/mobilenet_v3_small/mobilenet_v3_small.onnx) | [`mobilenet_v3_small`](ci_test_spacemit_ort_cases.1.json#L1749) | 2.54 | 0.113 | 224 × 224 | 使用通道注意力，分类头前保留 576 个特征通道。 |
| [MobileNet V3 Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/mobilenet_v3_large/mobilenet_v3_large.onnx) | [`mobilenet_v3_large`](ci_test_spacemit_ort_cases.1.json#L1503) | 5.47 | 0.433 | 224 × 224 | 使用更宽的卷积层，分类头前保留 960 个特征通道。 |
| [MnasNet 0.5](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mnasnet0_5.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/mnasnet0_5/mnasnet0_5.onnx) | [`mnasnet0_5`](ci_test_spacemit_ort_cases.3.json#L780) | 2.21 | 0.209 | 224 × 224 | 半宽版本，首层卷积输出 16 个通道。 |
| [MnasNet 1.0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mnasnet1_0.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/mnasnet1_0/mnasnet1_0.onnx) | [`mnasnet1_0`](ci_test_spacemit_ort_cases.3.json#L1071) | 4.36 | 0.629 | 224 × 224 | 标准宽度版本，首层卷积输出 32 个通道。 |
| [ShuffleNet V2 1.0×](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.shufflenet_v2_x1_0.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/shufflenet_v2_x1_0/shufflenet_v2_x1_0.onnx) | [`shufflenet_v2_x1_0`](ci_test_spacemit_ort_cases.2.json#L780) | 2.27 | 0.290 | 224 × 224 | 将分支输出拼接，再通过重塑和转置交换通道。 |
| [EfficientNet V1 B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/efficientnet_v1_b0/efficientnet_v1_b0.onnx) | [`efficientnet_v1_b0`](ci_test_spacemit_ort_cases.0.json#L2893) | 5.27 | 0.772 | 224 × 224 | 组合 3 × 3 和 5 × 5 深度卷积，通过通道注意力调节特征。 |
| [EfficientNet V1 B1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b1.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/efficientnet_v1_b1/efficientnet_v1_b1.onnx) | [`efficientnet_v1_b1`](ci_test_spacemit_ort_cases.0.json#L3530)、[分片 1](ci_test_spacemit_ort_cases.1.json#L4) | 7.76 | 1.14 | 224 × 224 | 增加重复块数量。本库的 B0 和 B1 使用相同的输入分辨率。 |
| [EfficientNet V2 S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/efficientnet_v2_s/efficientnet_v2_s.onnx) | [`efficientnet_v2_s`](ci_test_spacemit_ort_cases.1.json#L161) | 21.38 | 5.70 | 224 × 224 | 前段使用融合倒残差块，后段使用深度卷积和通道注意力。 |
| [OFA V100 GPU64 5ms](https://github.com/mit-han-lab/once-for-all) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/v100_gpu64_5ms/v100_gpu64_5ms.onnx) | [`v100_gpu64_5ms`](ci_test_spacemit_ort_cases.3.json#L1362) | 5.17 | 0.858 | 224 × 224 | 混用 3 × 3、5 × 5 和 7 × 7 卷积。 |

### 视觉 Transformer

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入尺寸 | 特征提取方式 |
|---|---|---:|---:|---|---|
| [ViT-B/16](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/vit_b_16/vit_b_16.onnx) | [`vit_b_16`](ci_test_spacemit_ort_cases.0.json#L2518) | 86.57 | 35.13 | 224 × 224 | 用 16 × 16 卷积把图像切成图块，投影到 768 维后做自注意力。 |
| [ViT Tiny](https://huggingface.co/timm/vit_tiny_r_s16_p8_224.augreg_in21k_ft_in1k) | [`vit_tiny`](ci_test_spacemit_ort_cases.3.json#L392) | 6.31 | 0.867 | 224 × 224 | 先用 7 × 7 卷积提取局部特征，再用 8 × 8 卷积得到 192 维图块表示。 |
| [Swin Tiny](https://github.com/microsoft/Swin-Transformer) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/swin-tiny_16xb64_in1k/swin-tiny_16xb64_in1k.onnx) | [`swin-tiny_16xb64_in1k`](ci_test_spacemit_ort_cases.2.json#L1362) | 28.27 | 8.98 | 224 × 224 | 从 4 × 4 图块开始，在局部窗口内做注意力，分阶段合并相邻图块。 |
| [Swin Small](https://github.com/microsoft/Swin-Transformer) · [ONNX](https://nexus.bianbu.xyz/repository/ModelZoo/classification/swin-small_16xb64_in1k/swin-small_16xb64_in1k.onnx) | [`swin-small_16xb64_in1k`](ci_test_spacemit_ort_cases.2.json#L1071) | 49.56 | 17.48 | 224 × 224 | 同样使用分层窗口注意力，比 Tiny 版堆叠更多注意力块。 |

## 目标跟踪

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [AVTrack DeiT Depth 6](https://github.com/wuyou3474/AVTrack) | [`tracking/avtrack_deit_depth6`](ci_test_spacemit_ort_cases.2.json#L489) | 5.37 | 3.54 | 128 × 128 的目标模板和 256 × 256 的搜索图 | 在 16 × 16 网格上输出 1 通道得分图、2 通道尺寸图和 2 通道偏移图，用于定位目标。 |
| [MixFormer V2](https://github.com/MCG-NJU/MixFormerV2) | [`tracking/mixformer_v2`](ci_test_spacemit_ort_cases.2.json#L683) | 16.23 | 9.64 | 两张 112 × 112 的模板图和一张 224 × 224 的搜索图 | 输出目标框 `pred_boxes [1,4]` 和得分 `pred_scores [1]`。 |

## 特征匹配

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [ALIKED-T16](https://github.com/Shiaoming/ALIKED) | [`matching/aliked-t16`](ci_test_spacemit_ort_cases.2.json#L1944) | 0.19 | 1.88 | 单张图像 `image [1,3,512,512]` | 提取 512 个关键点 `keypoints [1,512,2]`、描述子 `descriptors [1,512,64]` 和得分 `kpt_scores [1,512]`。 |
| [LightGlue](https://github.com/cvg/LightGlue) | [`matching/lightglue`](ci_test_spacemit_ort_cases.2.json#L586) | 11.32 | 32.88 | 两幅图的关键点 `[2,512,2]` 和描述子 `[2,512,256]` | 输出匹配得分矩阵 `[1,512,512]`，行、列分别对应两幅图的关键点。 |
| [TraqPoint](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/traqpoint/) | [`matching/traqpoint`](ci_test_spacemit_ort_cases.2.json#L2065) | 94.70 | 170.58 | `image [1,3,320,448]` | 关键点热图 `heatmap [1,1,320,448]` 和描述子图 `descriptor_map [1,256,80,112]`。 |
| [SLiM 帧编码](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/frame_encoder`](ci_test_spacemit_ort_cases.2.json#L2107) | 0.02 | 4.35 | 灰度图 `image [1,1,640,640]` | 单帧特征 `features [1,48,320,320]`。 |
| [SLiM 双帧骨干](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/pair_backbone`](ci_test_spacemit_ort_cases.2.json#L2149) | 14.87 | 61.01 | 两帧特征 `features0/1 [1,48,320,320]` | 每帧输出粗特征 `coarse0/1 [1,192,80,80]` 和细特征 `fine0/1 [1,48,640,640]`。 |
| [SLiM 粗匹配](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/coarse`](ci_test_spacemit_ort_cases.2.json#L2191) | 0 | 0.10 | 两帧粗特征、各 512 个 INT64 索引及 BOOL 有效掩码 | 置信度矩阵 `confidence [512,512]`。 |
| [SLiM 精匹配](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/refine`](ci_test_spacemit_ort_cases.2.json#L2233) | 0.82 | 30.07 | 两帧细特征及像素坐标 `coordinates0/1 [N,2]` | 第二帧修正坐标 `refined_coordinates1 [N,2]`，用例取 `N=128`。 |

ALIKED-T16 的 FP16 图包含 4 个 DeformConv，计算量计入卷积乘加，未计入双线性采样。输入和三个输出均为 FP32。用 `--tag aliked` 筛选 `matching_aliked_t16_fp16` 的 Default 用例。

- 精度与性能共用两组输入。第 0 组由 NumPy `np.random.default_rng(56).random((1, 3, 512, 512), dtype=np.float32)` 生成。第 1 组为三通道棋盘格，各通道的格子宽 × 高依次为 19 × 31、47 × 29、13 × 13 像素，左上角从 0.1 开始，与 0.9 交替。
- 参考输出由 x86_64 ONNX Runtime 1.31.1 CPU 生成。精度用例按原始 TopK 顺序逐元素比较（`atol = rtol = 1e-4`），关键点顺序变化会触发失败。

TraqPoint 和 SLiM 均为 FP16 模型，浮点输入输出为 FP32。用 `--tag traqpoint` 或 `--tag slim` 筛选 K3 Default 四线程用例。精度和性能共用固定输入，逐组件独立执行。每个输出须满足 `atol = rtol = 1e-3` 或余弦相似度 ≥ 0.999。

这 5 个模型的 `output_*.npy` 由 K3 Default 四线程生成（[spacemit-ep 5cf61fa4](https://github.com/spacemit-com/spacemit-ep/commit/5cf61fa4ee6c915b48e7646afb1f96b1bc4e0bff)，ONNX Runtime 1.31.1）。这些输出用于同配置回归，不能独立证明与 CPU 的数值一致性。刷新输出时保持各组件的输入不变。

- TraqPoint 使用合成纹理图。
- SLiM 使用同一张灰度纹理图和向右循环平移 16 像素、向下循环平移 8 像素的版本。各组件的输入保留原始 x86_64 ONNX Runtime 1.29.0 CPU 流程生成的特征和匹配点。双帧骨干读取两帧编码结果，其参数量包含固化的位置编码。粗匹配使用骨干的粗特征和带掩码的候选索引。精匹配使用骨干的细特征和置信度最高的 128 对双向匹配点。

## 人脸识别

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [ArcFace MobileFaceNet](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/backbones/mobilefacenet.py) | [`face_recognition/arcface_mobilefacenet`](ci_test_spacemit_ort_cases.3.json#L295) | 0.993 | 0.442 | 人脸图像 `[1,3,112,112]` | 128 维人脸特征 `[1,128]`，可用于人脸相似度比较。 |

## 情绪识别

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [Emotion LSTM](https://gitlab.dc.com:8443/ai/inference/spacemit-ep/-/merge_requests/195)（入库记录） | [`emotion_recognition/emotion_lstm`](ci_test_spacemit_ort_cases.7.json#L620) | 2.89 | 0.058 | 连续 10 步的特征 `[1,10,512]` | 两层 LSTM 汇总时序信息，输出 7 类情绪概率 `[1,7]`。 |

## 目标检测

### 单图 YOLO

`detection/` 下这 13 个模型使用相同的输入输出布局。输入 `images [1,3,640,640]`，输出
`output0 [1,84,8400]`。每个候选位置有 4 个框参数和 80 个类别分数。筛选候选框和去重由后处理完成。

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 首层通道 | Conv 节点数 |
|---|---|---:|---:|---:|---:|
| [YOLOv5n](https://docs.ultralytics.com/models/yolov5/) | [`yolov5n`](ci_test_spacemit_ort_cases.4.json#L1222) | 2.65 | 7.72 | 16 | 76 |
| [YOLOv5s](https://docs.ultralytics.com/models/yolov5/) | [`yolov5s`](ci_test_spacemit_ort_cases.4.json#L1740) | 9.14 | 24.00 | 32 | 76 |
| [YOLOv5m](https://docs.ultralytics.com/models/yolov5/) | [`yolov5m`](ci_test_spacemit_ort_cases.4.json#L816) | 25.09 | 64.21 | 48 | 98 |
| [YOLOv6n](https://github.com/meituan/YOLOv6) | [`yolov6n`](ci_test_spacemit_ort_cases.5.json#L410) | 4.49 | 12.93 | 16 | 60 |
| [YOLOv6s](https://github.com/meituan/YOLOv6) | [`yolov6s`](ci_test_spacemit_ort_cases.5.json#L816) | 16.44 | 44.38 | 32 | 60 |
| [YOLOv6m](https://github.com/meituan/YOLOv6) | [`yolov6m`](ci_test_spacemit_ort_cases.5.json#L4) | 51.98 | 160.56 | 48 | 86 |
| [YOLOv8n](https://docs.ultralytics.com/models/yolov8/) | [`yolov8n`](ci_test_spacemit_ort_cases.6.json#L255) | 3.15 | 8.74 | 16 | 64 |
| [YOLOv8s](https://docs.ultralytics.com/models/yolov8/) | [`yolov8s`](ci_test_spacemit_ort_cases.6.json#L661) | 11.16 | 28.60 | 32 | 64 |
| [YOLOv8m](https://docs.ultralytics.com/models/yolov8/) | [`yolov8m`](ci_test_spacemit_ort_cases.5.json#L1222)、[分片 6](ci_test_spacemit_ort_cases.6.json#L4) | 25.89 | 78.94 | 48 | 84 |
| [YOLO11n](https://docs.ultralytics.com/models/yolo11/) | [`yolo11n`](ci_test_spacemit_ort_cases.3.json#L1653) | 2.62 | 6.54 | 16 | 88 |
| [YOLO12n](https://github.com/sunsmarterjie/yolov12) | [`yolo12n`](ci_test_spacemit_ort_cases.4.json#L4) | 2.59 | 7.47 | 16 | 120 |
| [YOLO12s](https://github.com/sunsmarterjie/yolov12) | [`yolo12s`](ci_test_spacemit_ort_cases.4.json#L410) | 9.26 | 23.34 | 32 | 120 |
| [YOLO12m](https://github.com/sunsmarterjie/yolov12) | [`yolo12m`](ci_test_spacemit_ort_cases.3.json#L2059) | 20.17 | 70.72 | 64 | 130 |

### 文本提示、查询式检测与点云检测

| 模型与来源 | 目录与用例（`detection/`） | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [YOLOv8s-WorldV2](https://github.com/AILab-CVC/YOLO-World) | [`yolov8s-worldv2`](ci_test_spacemit_ort_cases.7.json#L1558) | 12.75 | 32.72 | 图像 `[1,3,640,640]` 和文本特征 `[1,80,512]` | 根据 80 组文本特征检测目标。样本输出 `[1,84,8400]`。 |
| [RF-DETR Nano](https://github.com/roboflow/rf-detr) | [`rfdetr_nano`](ci_test_spacemit_ort_cases.7.json#L495) | 26.87 | 31.71 | 图像 `[1,3,384,384]` | 300 个查询分别输出框 `dets [1,300,4]` 和类别分数 `labels [1,300,91]`。 |
| [CenterPoint](https://github.com/tianweiy/CenterPoint) | [`centerpoint`](ci_test_spacemit_ort_cases.7.json#L127) | 5.98 | 128.06 | 体素 `voxels [30000,20,5]`、每个体素的点数 `num_points [30000]`、坐标 `coors [30000,4]` | 在 128 × 128 网格上分别输出分类、框回归和方向预测，通道数依次为 10、48、12。 |

## 姿态与动作

三种 YOLOv8 Pose 都接收单张图像 `[1,3,640,640]`，输出 `[1,56,8400]`。每个候选包含
4 个框参数、1 个置信度和 17 组关键点三元组。ST-GCN 则使用 14 个关节点的时间序列。
若要串联这两类模型，需要先跟踪同一个人、对齐关节定义并组织时间序列。

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 特点 |
|---|---|---:|---:|---|
| [YOLOv8n Pose](https://docs.ultralytics.com/models/yolov8/) | [`pose/yolov8n`](ci_test_spacemit_ort_cases.6.json#L1162) | 3.29 | 9.18 | 首层卷积输出 16 通道，图中有 73 个卷积节点。 |
| [YOLOv8s Pose](https://docs.ultralytics.com/models/yolov8/) | [`pose/yolov8s`](ci_test_spacemit_ort_cases.6.json#L1257) | 11.62 | 30.19 | 与 n 版的卷积节点数相同，首层输出扩展到 32 通道。 |
| [YOLOv8m Pose](https://docs.ultralytics.com/models/yolov8/) | [`pose/yolov8m`](ci_test_spacemit_ort_cases.6.json#L1067) | 26.45 | 81.02 | 首层卷积输出 48 通道，图中有 93 个卷积节点。 |
| [ST-GCN](https://github.com/yysijie/st-gcn) | [`action/stgcn`](ci_test_spacemit_ort_cases.7.json#L1440) | 6.14 | 1.93 | 输入 30 帧关节特征 `pts [1,3,30,14]` 和运动特征 `mot [1,2,30,14]`，输出 7 个动作分数 `[1,7]`。 |

## 图像分割

### 语义分割

两个 DeepLabV3+ 模型都接收 `image [1,3,512,512]`，输出 `probabilities [1,21,512,512]`。沿类别轴取最大值所在的索引，可得到每个像素的类别。

| 模型与来源 | 目录与用例（`segmentation/`） | 参数量 (M) | GFLOPs | 特征提取方式 |
|---|---|---:|---:|---|
| [DeepLabV3+ MobileNetV3 Large](https://arxiv.org/abs/1802.02611) | [`deeplabv3plus_mobilenetv3large`](ci_test_spacemit_ort_cases.7.json#L974) | 3.50 | 9.45 | 用轻量卷积主干提取特征，通过不同膨胀率的空洞卷积汇集上下文。 |
| [DeepLabV3+ ResNet-50](https://github.com/tensorflow/models/blob/master/research/deeplab/README.md) | [`deeplabv3plus_resnet50`](ci_test_spacemit_ort_cases.7.json#L1206) | 26.66 | 73.76 | 用残差主干提取特征，解码后恢复到输入分辨率。 |

### 实例分割

**YOLOv8 Seg** 的三个规格都接收 `[1,3,640,640]` 图像，按相同顺序导出 13 个张量。

| 模型与来源 | 目录与用例（`segmentation/`） | 参数量 (M) | GFLOPs | 首层通道 | Conv 节点数 |
|---|---|---:|---:|---:|---:|
| [YOLOv8n Seg](https://docs.ultralytics.com/models/yolov8/) | [`yolov8n`](ci_test_spacemit_ort_cases.6.json#L1447) | 3.40 | 12.00 | 16 | 75 |
| [YOLOv8s Seg](https://docs.ultralytics.com/models/yolov8/) | [`yolov8s`](ci_test_spacemit_ort_cases.6.json#L1542) | 11.81 | 40.09 | 32 | 75 |
| [YOLOv8m Seg](https://docs.ultralytics.com/models/yolov8/) | [`yolov8m`](ci_test_spacemit_ort_cases.6.json#L1352) | 27.27 | 104.54 | 48 | 95 |

**[YOLOE-v8s Seg](https://github.com/THU-MIG/yoloe)** · [`segmentation/yoloe-v8s-seg`](ci_test_spacemit_ort_cases.7.json#L1676) · 参数量 **13.55 M** · **41.95 GFLOPs**

输入图像 `images [1,3,640,640]` 和文本特征 `txt_feats [1,80,512]`，输出检测与掩码系数 `output0 [1,116,8400]` 及掩码原型 `output1 [1,32,160,160]`。

### 提示式分割

**[MobileSAM 解码器](https://github.com/ChaoningZhang/MobileSAM)** · [`segmentation/mobilesam/decoder_points2`](ci_test_spacemit_ort_cases.7.json#L377) · 参数量 **4.06 M** · **0.735 GFLOPs**

输入图像嵌入 `[1,256,28,28]`、两点提示坐标与标签及掩码输入，输出 4 张候选掩码 `[1,4,112,112]` 与质量分数 `[1,4]`。

## 深度估计

| 模型与来源 | 目录与用例（`depth/`） | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [Depth Anything 3 Small（DA3 Small）](https://huggingface.co/depth-anything/DA3-SMALL) | [`da3_small`](ci_test_spacemit_ort_cases.7.json#L4) | 24.47 | 52.41 | 单张图像 `image [1,3,280,504]` | 逐像素深度 `depth [1,1,280,504]`。 |
| LAS2-M（双目视差） | [`las2_m`](ci_test_spacemit_ort_cases.7.json#L2371) | 10.36 | 16.88 | 双目左/右图 `left`、`right [1,3,288,384]`（FP16） | 左图视差 `disp [1,1,288,384]`（FP16）。 |

## 视觉编码器

| 模型与来源 | 目录与用例（`vision_encoder/`） | 参数量 (M) | GFLOPs | 输入 | 输出 |
|---|---|---:|---:|---|---|
| [FastVLM 0.5B](https://github.com/apple/ml-fastvlm) | [`fastvlm/512/fp16`](ci_test_spacemit_ort_cases.8.json#L228) | 126.25 | 119.57 | `pixel_values [1,3,512,512]` | `image_embeds [1,64,896]` |
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [`qwen3_5_0.8b/384/fp16`](ci_test_spacemit_ort_cases.8.json#L319) | 100.60 | 115.06 | `image [1,3,384,384]` | `image_embeds [144,1024]` |
| [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) | [`qwen3_5_2b/384/fp16`](ci_test_spacemit_ort_cases.8.json#L410) | 331.42 | 389.57 | `image [1,3,384,384]` | `image_embeds [144,2048]` |
| [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [`qwen3_5_4b/384/fp16`](ci_test_spacemit_ort_cases.8.json#L501) | 333.52 | 390.17 | `image [1,3,384,384]` | `image_embeds [144,2560]` |
| [Qwen3-VL 30B-A3B](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) | [`qwen3_vl_30b_a3b/768/dynq`](ci_test_spacemit_ort_cases.8.json#L559) | 538.96 | 2704.15 | `image [1,3,768,768]` | `image_embeds` 和 `deepstack_image_embeds_0` 至 `_2`，各为 `[576,2048]` |

## 语音

下表采用单条样本形状，`T` 表示输入时间步数，`L` 表示输入符号数，`M` 表示输出声学帧数。计算量按性能用例的输入尺寸估算。

| 模型与来源 | 目录与用例（`speech/`） | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [Gemma4 ASR E2B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/gemma4-asr-E2B-q40.tar.gz) | [`gemma4_asr_e2b/audio_encoder`](ci_test_spacemit_ort_cases.8.json#L617) | 294.79 | 209.95 | `input_features [1,T,128]`、布尔 `input_features_mask [1,T]` | `audio_embeddings [1,U,1536]`、布尔 `audio_token_mask [1,U]`，U 为 T 除以 4 向上取整。 |
| [Fun-ASR Nano 2512 编码器前端](https://github.com/modelscope/FunASR) | [`fun_asr_nano_2512/encoder_frontend`](ci_test_spacemit_ort_cases.8.json#L116) | 219.04 | 111.15 | `lfr_features [1,T,560]` | `hidden_states [1,T,512]` |
| [Fun-ASR Nano 2512 编码器后端](https://github.com/modelscope/FunASR) | [`fun_asr_nano_2512/encoder_backend`](ci_test_spacemit_ort_cases.8.json#L4) | 12.61 | 6.40 | `hidden_states [1,T,512]` | `audio_embeddings [1,T,1024]` |
| [Qwen3-ASR 0.6B 编码器前端](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | [`qwen3_asr_0.6b/encoder_frontend`](ci_test_spacemit_ort_cases.7.json#L1794) | 11.03 | 4.39 | 对数梅尔频谱 `chunk_mel [1,128,100]` | 降采样输出 `chunk_out [1,13,896]`。 |
| [Qwen3-ASR 0.6B 编码器后端](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | [`qwen3_asr_0.6b/encoder_backend`](ci_test_spacemit_ort_cases.7.json#L1872) | 175.39 | 45.89 | `hidden_states [1,T,896]`、`attention_mask [1,1,T,T]` | 音频编码特征 `last_hidden_state [1,T,1024]`（性能默认 `T=128`）。 |
| [Qwen3-ASR 1.7B 编码器前端](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | [`qwen3_asr_1.7b/encoder_frontend`](ci_test_spacemit_ort_cases.7.json#L2512) | 12.02 | 4.41 | 对数梅尔频谱 `chunk_mel [1,128,100]` | 降采样输出 `chunk_out [1,13,1024]`。 |
| [Qwen3-ASR 1.7B 编码器后端](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | [`qwen3_asr_1.7b/encoder_backend`](ci_test_spacemit_ort_cases.7.json#L2653) | 307.07 | 79.73 | `hidden_states [1,T,1024]`、`attention_mask [1,1,T,T]` | 音频编码特征 `last_hidden_state [1,T,2048]`（性能默认 `T=128`）。 |
| [SenseVoice Small](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | [`sensevoice`](ci_test_spacemit_ort_cases.7.json#L2166) | 234.00 | 25.64 | 语音特征 `x [1,T,560]` 及长度/语种/归一化标记 | CTC 识别分数 `logits`（性能默认 `T=50`）。 |
| [Matcha-TTS 声学模型](https://huggingface.co/csukuangfj/matcha-icefall-zh-en) | [`matcha_acoustic`](ci_test_spacemit_ort_cases.7.json#L1989) | 32.17 | 8.26 | 符号序列 `x [1,L]`、长度及噪声/时长系数 | 梅尔频谱 `mel [1,80,M]`（性能默认 `L=16`）。 |
| [Zipformer 中文流式 14M 编码器](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23) | [`zipformer_zh_14m/encoder`](ci_test_spacemit_ort_cases.7.json#L3296) | 8.51 | 0.155 | `x [1,39,80]` 和 35 路流式缓存 | `encoder_out [1,8,320]` 和 35 路更新后的缓存。 |
| [Zipformer 中文流式 14M 解码器](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23) | [`zipformer_zh_14m/decoder`](ci_test_spacemit_ort_cases.7.json#L3422) | 1.88 | 0.00021 | 两个空白符号 `y [1,2]` | 初始上下文特征 `decoder_out [1,320]`。 |
| [Zipformer 中文流式 14M 联合网络](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23) | [`zipformer_zh_14m/joiner`](ci_test_spacemit_ort_cases.7.json#L3545) | 1.78 | 0.00354 | 编码器首帧和解码器特征，各为 `[1,320]` | 词表分数 `logit [1,5537]`。 |
| [Piper Lessac Medium 英文合成](https://huggingface.co/csukuangfj/vits-piper-en_US-lessac-medium) | [`vits_piper_en_us_lessac_medium`](ci_test_spacemit_ort_cases.7.json#L3680) | 15.65 | 19.26 | 音素 ID `input [1,143]`、长度和 `scales=[0,1,0]` | 22.05 kHz 波形 `output [1,1,1,80128]`。 |
| [MeloTTS](https://github.com/myshell-ai/MeloTTS)（已有 dynq 导出） | [`melotts`](ci_test_spacemit_ort_cases.7.json#L3812) | 42.16 | 50.82 | 固定 16 个符号、声调、语种、说话人、两路零值 BERT 特征及控制参数 | 波形 `audio [1,1,37376]`。 |

以上 Zipformer、Piper 和 MeloTTS 的精度与性能用例仅运行 `ort_default` 的 K1-T4、K3-T4 和 K3-T8。每个组件独立计时，性能与精度复用同一组输入。Zipformer 使用[上游工作流](https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/riscv64-spacemit-linux.yaml)所选 `test_wavs/0.wav` 的第二个分块及第一块产生的缓存。Piper 用工作流原句生成音素，两种合成模型都关闭随机噪声。波形长度和计算量对应当前样本。

## 自然语言理解

| 模型与来源 | 目录与用例（`nlp/`） | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [Laya](https://huggingface.co/jhu-clsp/mmBERT-base)（基于 mmBERT-base） | [`laya`](ci_test_spacemit_ort_cases.7.json#L2846) | 321.91 | 22.71 | `input_ids` / `attention_mask [Q,S]`、`marker_pos` / `marker_mask [Q,O]`、`qtype [Q]` | 选项分数 `logits [Q,O]` 与动作分数 `act_logits [Q,2]`（性能默认 `Q=2, S=45`）。 |

## 统计口径

- **参数量**：按推理图中权重、偏置、归一化参数及嵌入等常数张量的唯一元素数估算，排除量化参数与运行时缓冲区。
- **计算量**：按单次前向中卷积、转置卷积、Gemm、矩阵乘法、Einsum 与 LSTM 门控的乘加数（1 MAC = 2 FLOPs）估算，不含逐元素、归一化与数据搬运开销；动态模型按性能用例的输入尺寸统计。

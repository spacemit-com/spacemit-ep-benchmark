# 基准模型速查

[图像分类](#图像分类) · [目标跟踪](#目标跟踪) · [特征匹配](#特征匹配) · [人脸识别](#人脸识别) · [情绪识别](#情绪识别) · [目标检测](#目标检测) · [姿态与动作](#姿态与动作) · [图像分割](#图像分割) · [深度估计](#深度估计) · [超分辨率](#超分辨率) · [文字识别](#文字识别) · [视觉编码器](#视觉编码器) · [语音](#语音) · [自然语言理解](#自然语言理解)

[用例入口](ci_test_spacemit_ort_cases.json) · [模型清单](../manifests/models.sha256.json) · [统计口径](#统计口径)

## 图像分类

分类模型（`classification/`）输入单张三通道图像，尺寸按高 × 宽标注。除表中另有说明，输出为 `[1,1000]`。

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
| [NanoTrack 模板分支](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/nanotrack/nanotrack_backbone1.onnx) | [`tracking/nanotrack/backbone1`](ci_test_spacemit_ort_cases.9.json#L620) | 0.53 | 0.137 | 模板图 `[1,3,127,127]` | 模板特征 `[1,96,8,8]`。 |
| [NanoTrack 搜索分支](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/nanotrack/nanotrack_backbone2.q.onnx) | [`tracking/nanotrack/backbone2`](ci_test_spacemit_ort_cases.9.json#L693) | 0.53 | 0.548 | 搜索图 `[1,3,255,255]` | 搜索特征 `[1,96,16,16]`。 |
| [NanoTrack 跟踪头](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/nanotrack/nanotrack_head.q.onnx) | [`tracking/nanotrack/head`](ci_test_spacemit_ort_cases.9.json#L768) | 0.096 | 0.048 | 模板和搜索特征 | 分类分数 `[1,2,16,16]` 和边框回归量 `[1,4,16,16]`。 |

## 特征匹配

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [ALIKED-T16](https://github.com/Shiaoming/ALIKED) | [`matching/aliked-t16`](ci_test_spacemit_ort_cases.2.json#L1944) | 0.19 | 1.88 | 单张图像 `image [1,3,512,512]` | 提取 512 个关键点 `keypoints [1,512,2]`、描述子 `descriptors [1,512,64]` 和得分 `kpt_scores [1,512]`。 |
| [LightGlue](https://github.com/cvg/LightGlue) | [`matching/lightglue`](ci_test_spacemit_ort_cases.2.json#L586) | 11.32 | 32.88 | 两幅图的关键点 `[2,512,2]` 和描述子 `[2,512,256]` | 输出匹配得分矩阵 `[1,512,512]`，行、列分别对应两幅图的关键点。 |
| [TraqPoint](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/traqpoint/) | [`matching/traqpoint`](ci_test_spacemit_ort_cases.2.json#L2065) | 94.70 | 170.58 | `image [1,3,320,448]` | 关键点热图 `heatmap [1,1,320,448]` 和描述子图 `descriptor_map [1,256,80,112]`。 |
| [SLiM 帧编码](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/frame_encoder`](ci_test_spacemit_ort_cases.2.json#L2140) | 0.02 | 4.35 | 灰度图 `image [1,1,640,640]` | 单帧特征 `features [1,48,320,320]`。 |
| [SLiM 双帧骨干](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/pair_backbone`](ci_test_spacemit_ort_cases.2.json#L2215) | 14.87 | 61.01 | 两帧特征 `features0/1 [1,48,320,320]` | 每帧输出粗特征 `coarse0/1 [1,192,80,80]` 和细特征 `fine0/1 [1,48,640,640]`。 |
| [SLiM 粗匹配](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/coarse`](ci_test_spacemit_ort_cases.2.json#L2290) | 0 | 0.10 | 两帧粗特征、各 512 个 INT64 索引及 BOOL 有效掩码 | 置信度矩阵 `confidence [512,512]`。 |
| [SLiM 精匹配](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/slim/) | [`matching/slim/refine`](ci_test_spacemit_ort_cases.2.json#L2365) | 0.82 | 30.07 | 两帧细特征及像素坐标 `coordinates0/1 [N,2]` | 第二帧修正坐标 `refined_coordinates1 [N,2]`，用例取 `N=128`。 |

## 人脸识别

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [ArcFace MobileFaceNet](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/backbones/mobilefacenet.py) | [`face_recognition/arcface_mobilefacenet`](ci_test_spacemit_ort_cases.3.json#L295) | 0.993 | 0.442 | 人脸图像 `[1,3,112,112]` | 128 维人脸特征 `[1,128]`，可用于人脸相似度比较。 |
| [Buffalo-L 人脸检测](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/buffalo_l/) | [`face_recognition/buffalo_l/det_10g`](ci_test_spacemit_ort_cases.9.json#L1246) | 4.23 | 26.68 | 动态尺寸，样本为 `[1,3,640,640]` | 三个尺度的分数、边框和五点坐标。 |
| [Buffalo-L 人脸检测（固定尺寸）](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/buffalo_l/) | [`face_recognition/buffalo_l/det_10g_fixed`](ci_test_spacemit_ort_cases.9.json#L1337) | 4.23 | 26.68 | `[1,3,640,640]` | 三个尺度的分数、边框和五点坐标。 |
| [Buffalo-L 3D 关键点](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/buffalo_l/) | [`face_recognition/buffalo_l/1k3d68`](ci_test_spacemit_ort_cases.9.json#L1068) | 35.89 | 6.11 | 人脸图像 `[1,3,192,192]` | `[1,3309]`，取末尾 68 个三维点。 |
| [Buffalo-L 2D 关键点](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/buffalo_l/) | [`face_recognition/buffalo_l/2d106det`](ci_test_spacemit_ort_cases.9.json#L1157) | 1.25 | 0.224 | 人脸图像 `[1,3,192,192]` | 106 个二维点 `[1,212]`。 |
| [Buffalo-L GenderAge](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/buffalo_l/) | `face_recognition/buffalo_l/genderage`（[FP32](ci_test_spacemit_ort_cases.9.json#L1412) / [INT8](ci_test_spacemit_ort_cases.9.json#L1501)） | 0.33 / 0.31 | 0.019 | 对齐人脸 `[1,3,96,96]` | 两项分类分数和年龄回归值 `[1,3]`。 |
| [Buffalo-L ArcFace R50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/buffalo_l/) | [`face_recognition/buffalo_l/w600k_r50`](ci_test_spacemit_ort_cases.9.json#L1592) | 43.58 | 12.62 | 对齐人脸 `[1,3,112,112]` | 人脸特征 `[1,512]`。 |

## 情绪识别

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [Emotion LSTM](https://gitlab.dc.com:8443/ai/inference/spacemit-ep/-/merge_requests/195)（入库记录） | [`emotion_recognition/emotion_lstm`](ci_test_spacemit_ort_cases.7.json#L620) | 2.89 | 0.058 | 连续 10 步的特征 `[1,10,512]` | 两层 LSTM 汇总时序信息，输出 7 类情绪概率 `[1,7]`。 |

## 目标检测

### 单图 YOLO

单图 YOLO（`detection/`）输入 `images [1,3,640,640]`，输出 `output0 [1,84,8400]`，每个候选含 4 个框参数和 80 个类别分数。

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

### 其他检测模型

| 模型与来源 | 目录与用例（`detection/`） | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [YOLOv8s-WorldV2](https://github.com/AILab-CVC/YOLO-World) | [`yolov8s-worldv2`](ci_test_spacemit_ort_cases.7.json#L1558) | 12.75 | 32.72 | 图像 `[1,3,640,640]` 和文本特征 `[1,80,512]` | 根据 80 组文本特征检测目标。样本输出 `[1,84,8400]`。 |
| [RF-DETR Nano](https://github.com/roboflow/rf-detr) | [`rfdetr_nano`](ci_test_spacemit_ort_cases.7.json#L495) | 26.87 | 31.71 | 图像 `[1,3,384,384]` | 300 个查询分别输出框 `dets [1,300,4]` 和类别分数 `labels [1,300,91]`。 |
| [CenterPoint](https://github.com/tianweiy/CenterPoint) | [`centerpoint`](ci_test_spacemit_ort_cases.7.json#L127) | 5.98 | 128.06 | 体素 `voxels [30000,20,5]`、每个体素的点数 `num_points [30000]`、坐标 `coors [30000,4]` | 在 128 × 128 网格上分别输出分类、框回归和方向预测，通道数依次为 10、48、12。 |
| [YOLO26n-OBB](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo26_obb/yolo26n-obb.fp16.onnx) | [`yolo26n_obb`](ci_test_spacemit_ort_cases.9.json#L304) | 2.45 | 5.57 | 图像 `[1,3,640,640]` | 旋转框预测 `[1,20,8400]`。 |
| [YOLOP](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolop/yolop-288-512-sim.q.onnx) | [`yolop`](ci_test_spacemit_ort_cases.9.json#L470) | 7.93 | 11.10 | 图像 `[1,3,288,512]` | 三路目标检测特征图、可行驶区域和车道线分割图。 |
| [DEIMv2-N](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/deimv2/deimv2n.fp16.onnx) | [`deimv2n`](ci_test_spacemit_ort_cases.9.json#L843) | 3.61 | 7.02 | 图像 `[1,3,640,640]` 和原图尺寸 `orig_target_sizes [1,2]` | 300 个候选的类别、边框和分数。 |
| [YOLO26n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo26/) | `yolo26n`（[FP16](ci_test_spacemit_ort_cases.9.json#L918) / [INT8](ci_test_spacemit_ort_cases.9.json#L993)） | 2.41 | 2.98 / 5.48 | FP16 `[1,3,640,352]`，INT8 `[1,3,640,640]` | 300 个候选框、分数和类别 `[1,300,6]`。 |

## 姿态与动作

YOLOv8 Pose 输入 `[1,3,640,640]`，输出 `[1,56,8400]`，每个候选含 4 个框参数、1 个置信度和 17 组关键点三元组。

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 特点 |
|---|---|---:|---:|---|
| [YOLOv8n Pose](https://docs.ultralytics.com/models/yolov8/) | [`pose/yolov8n`](ci_test_spacemit_ort_cases.6.json#L1162) | 3.29 | 9.18 | 首层卷积输出 16 通道，图中有 73 个卷积节点。 |
| [YOLOv8s Pose](https://docs.ultralytics.com/models/yolov8/) | [`pose/yolov8s`](ci_test_spacemit_ort_cases.6.json#L1257) | 11.62 | 30.19 | 与 n 版的卷积节点数相同，首层输出扩展到 32 通道。 |
| [YOLOv8m Pose](https://docs.ultralytics.com/models/yolov8/) | [`pose/yolov8m`](ci_test_spacemit_ort_cases.6.json#L1067) | 26.45 | 81.02 | 首层卷积输出 48 通道，图中有 93 个卷积节点。 |
| [ST-GCN](https://github.com/yysijie/st-gcn) | [`action/stgcn`](ci_test_spacemit_ort_cases.7.json#L1440) | 6.14 | 1.93 | 输入 30 帧关节特征 `pts [1,3,30,14]` 和运动特征 `mot [1,2,30,14]`，输出 7 个动作分数 `[1,7]`。 |
| [RTMPose-S](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/rtmpose/rtmpose_s.fp16.onnx) | [`pose/rtmpose_s`](ci_test_spacemit_ort_cases.9.json#L229) | 5.47 | 1.35 | 输入 `[1,3,256,192]`，输出 17 个关键点的坐标分布 `simcc_x [1,17,384]` 和 `simcc_y [1,17,512]`。 |

## 图像分割

### 语义分割

DeepLabV3+ 输入 `image [1,3,512,512]`，输出 `probabilities [1,21,512,512]`。

| 模型与来源 | 目录与用例（`segmentation/`） | 参数量 (M) | GFLOPs | 特征提取方式 |
|---|---|---:|---:|---|
| [DeepLabV3+ MobileNetV3 Large](https://arxiv.org/abs/1802.02611) | [`deeplabv3plus_mobilenetv3large`](ci_test_spacemit_ort_cases.7.json#L974) | 3.50 | 9.45 | 用轻量卷积主干提取特征，通过不同膨胀率的空洞卷积汇集上下文。 |
| [DeepLabV3+ ResNet-50](https://github.com/tensorflow/models/blob/master/research/deeplab/README.md) | [`deeplabv3plus_resnet50`](ci_test_spacemit_ort_cases.7.json#L1206) | 26.66 | 73.76 | 用残差主干提取特征，解码后恢复到输入分辨率。 |

### 实例分割

YOLOv8 Seg 输入 `[1,3,640,640]`，输出 13 个张量。

| 模型与来源 | 目录与用例（`segmentation/`） | 参数量 (M) | GFLOPs | 首层通道 | Conv 节点数 |
|---|---|---:|---:|---:|---:|
| [YOLOv8n Seg](https://docs.ultralytics.com/models/yolov8/) | [`yolov8n`](ci_test_spacemit_ort_cases.6.json#L1447) | 3.40 | 12.00 | 16 | 75 |
| [YOLOv8s Seg](https://docs.ultralytics.com/models/yolov8/) | [`yolov8s`](ci_test_spacemit_ort_cases.6.json#L1542) | 11.81 | 40.09 | 32 | 75 |
| [YOLOv8m Seg](https://docs.ultralytics.com/models/yolov8/) | [`yolov8m`](ci_test_spacemit_ort_cases.6.json#L1352) | 27.27 | 104.54 | 48 | 95 |

**[YOLOE-v8s Seg](https://github.com/THU-MIG/yoloe)** · [`segmentation/yoloe-v8s-seg`](ci_test_spacemit_ort_cases.7.json#L1676) · 参数量 **13.55 M** · **41.95 GFLOPs**

输入图像 `images [1,3,640,640]` 和文本特征 `txt_feats [1,80,512]`，输出检测与掩码系数 `output0 [1,116,8400]` 及掩码原型 `output1 [1,32,160,160]`。

### 提示式分割

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [MobileSAM Tiny 编码器](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilesam1/mobilesam_encoder_tiny_sim.fp16.onnx) | [`segmentation/mobilesam/encoder_tiny`](ci_test_spacemit_ort_cases.9.json#L154) | 6.95 | 14.19 | 图像 `[1,3,448,448]` | 图像嵌入 `[1,256,28,28]`。 |
| [MobileSAM 解码器](https://github.com/ChaoningZhang/MobileSAM) | [`segmentation/mobilesam/decoder_points2`](ci_test_spacemit_ort_cases.7.json#L377) | 4.06 | 0.735 | 图像嵌入 `[1,256,28,28]`、两点提示坐标与标签及掩码输入 | 候选掩码 `[1,4,112,112]` 与质量分数 `[1,4]`。 |

## 深度估计

| 模型与来源 | 目录与用例（`depth/`） | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [Depth Anything 3 Small（DA3 Small）](https://huggingface.co/depth-anything/DA3-SMALL) | [`da3_small`](ci_test_spacemit_ort_cases.7.json#L4) | 24.47 | 52.41 | 单张图像 `image [1,3,280,504]` | 逐像素深度 `depth [1,1,280,504]`。 |
| LAS2-M（双目视差） | [`las2_m`](ci_test_spacemit_ort_cases.7.json#L2371) | 10.36 | 16.88 | 双目左/右图 `left`、`right [1,3,288,384]`（FP16） | 左图视差 `disp [1,1,288,384]`（FP16）。 |
| [BANet2D Small](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/banet2d/banet_2d_small_512x640_resize_mode_nearest_slice_sim.q.onnx) | [`banet2d_small`](ci_test_spacemit_ort_cases.9.json#L545) | 1.43 | 11.58 | 双目图像 `[2,3,512,640]` | 视差图 `pred_disp [1,1,512,640]`。 |

## 超分辨率

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [SRVGGNet ×2](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/srvggnet/srvggnet_x2_f16_mse_ch22.simplified.q.onnx) | [`super_resolution/srvggnet_x2`](ci_test_spacemit_ort_cases.9.json#L379) | 0.038 | 1.85 | 单通道图像 `[1,1,H,W]`，用例取 128 × 192 | 放大两倍的图像 `[1,1,2H,2W]`。 |

## 文字识别

| 模型与来源 | 目录与用例 | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [PP-OCRv6 Tiny 检测](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/ppocr/PP-OCRv6_tiny_det_640x640.fp16.onnx) | [`ocr/ppocrv6_tiny/det`](ci_test_spacemit_ort_cases.9.json#L4) | 0.43 | 2.65 | 图像 `[1,3,640,640]` | 文字概率图 `[1,1,640,640]`。 |
| [PP-OCRv6 Tiny 识别](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/ppocr/PP-OCRv6_tiny_rec_48x320.dynq.onnx) | [`ocr/ppocrv6_tiny/rec`](ci_test_spacemit_ort_cases.9.json#L79) | 1.10 | 0.369 | 文本行图像 `[1,3,48,320]` | 字符概率 `[1,40,6906]`。 |

## 视觉编码器

| 模型与来源 | 目录与用例（`vision_encoder/`） | 参数量 (M) | GFLOPs | 输入 | 输出 |
|---|---|---:|---:|---|---|
| [FastVLM 0.5B](https://github.com/apple/ml-fastvlm) | [`fastvlm/512/fp16`](ci_test_spacemit_ort_cases.8.json#L228) | 126.25 | 119.57 | `pixel_values [1,3,512,512]` | `image_embeds [1,64,896]` |
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [`qwen3_5_0.8b/384/fp16`](ci_test_spacemit_ort_cases.8.json#L319) | 100.60 | 115.06 | `image [1,3,384,384]` | `image_embeds [144,1024]` |
| [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) | [`qwen3_5_2b/384/fp16`](ci_test_spacemit_ort_cases.8.json#L410) | 331.42 | 389.57 | `image [1,3,384,384]` | `image_embeds [144,2048]` |
| [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [`qwen3_5_4b/384/fp16`](ci_test_spacemit_ort_cases.8.json#L501) | 333.52 | 390.17 | `image [1,3,384,384]` | `image_embeds [144,2560]` |
| [Qwen3-VL 30B-A3B](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) | [`qwen3_vl_30b_a3b/768/dynq`](ci_test_spacemit_ort_cases.8.json#L559) | 538.96 | 2704.15 | `image [1,3,768,768]` | `image_embeds` 和 `deepstack_image_embeds_0` 至 `_2`，各为 `[576,2048]` |

## 语音

`T` 表示输入时间步数，`L` 表示输入符号数，`M` 表示输出声学帧数。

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

## 自然语言理解

| 模型与来源 | 目录与用例（`nlp/`） | 参数量 (M) | GFLOPs | 输入 | 输出与用途 |
|---|---|---:|---:|---|---|
| [Laya](https://huggingface.co/jhu-clsp/mmBERT-base)（基于 mmBERT-base） | [`laya`](ci_test_spacemit_ort_cases.7.json#L2846) | 321.91 | 22.71 | `input_ids` / `attention_mask [Q,S]`、`marker_pos` / `marker_mask [Q,O]`、`qtype [Q]` | 选项分数 `logits [Q,O]` 与动作分数 `act_logits [Q,2]`（性能默认 `Q=2, S=45`）。 |

## 统计口径

- **参数量**（单位为百万）按推理图中权重、偏置、归一化参数及嵌入等常数张量的唯一元素数估算，排除量化参数与运行时缓冲区。
- **计算量**（GFLOPs）按单次前向中卷积、转置卷积、Gemm、矩阵乘法、Einsum 与 LSTM 门控的乘加数（1 MAC = 2 FLOPs）估算，不含逐元素、归一化与数据搬运开销。动态模型按性能用例的输入尺寸统计。

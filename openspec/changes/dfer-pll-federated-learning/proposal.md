## Why

动态人脸表情识别（DFER）在虚拟课堂、远程医疗等场景中需要处理现实标注噪声（标签模糊性）和数据隐私约束（跨机构数据不可共享）。本变更提案基于 Daffa et al. (2023) 的论文，将部分标签学习（Partial Label Learning, PLL）与联邦学习（Federated Learning, FL）集成到 DFER 系统，解决标注不完整与数据孤岛两大核心问题。

## What Changes

- **新增** 动态人脸表情识别核心模型（CNN + LSTM / Transformer 时序特征提取器），支持 7 种基本表情分类
- **新增** 部分标签学习训练策略：每个样本仅有候选标签集，通过 partial softmax loss 逐步消歧真实标签
- **新增** 联邦学习框架：多客户端本地训练 + FedAvg 服务器聚合，保护原始视频数据隐私
- **新增** 数据预处理流水线：面部检测、帧采样、标准化，兼容 DFEW / FERV39K / MAFW 数据集
- **新增** 评估模块：WAR（加权准确率）、UAR（非加权准确率）指标，以及联邦学习轮次收敛曲线

## Capabilities

### New Capabilities

- `dfer-model`: 动态表情识别模型——时序视频帧特征提取与 7 类表情分类推理
- `partial-label-training`: 部分标签学习训练策略——候选标签消歧、partial softmax loss 计算与置信度更新
- `federated-learning-framework`: 联邦学习框架——客户端本地训练、FedAvg 服务器聚合、通信轮次管理
- `data-pipeline`: 数据预处理流水线——视频帧采样、人脸检测裁剪、标准化及部分标签数据集加载

### Modified Capabilities

<!-- 当前无已有 spec，无需填写 -->

## Impact

- **代码**: 新增 `src/models/`, `src/training/`, `src/federated/`, `src/data/` 模块
- **依赖**: PyTorch ≥ 1.12、torchvision、OpenCV、MTCNN（人脸检测）、PySyft 或 Flower（联邦学习框架）
- **数据集**: 需要 DFEW（Dynamic Facial Expression in the Wild）或 FERV39K 数据集访问权限
- **计算资源**: 多 GPU 训练支持（联邦学习模拟多客户端需要充足显存）
- **API**: 提供推理接口 `predict(video_path) -> expression_label`，以及联邦训练协调接口

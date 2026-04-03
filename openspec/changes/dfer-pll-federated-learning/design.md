## Context

本项目复现 Daffa et al. (2023) 论文：将部分标签学习（PLL）与自监督联邦学习（Self-Supervised FL）结合，用于动态人脸表情识别（DFER）。

**当前状态**: 空项目，从零构建。

**约束**:
- 联邦学习使用纯 Python 模拟，不依赖 Flower/PySyft 等框架
- 模型轻量化，支持单机多客户端模拟
- 数据集以 DFEW 为主，支持自定义视频数据

## Goals / Non-Goals

**Goals:**
- 实现 CNN+LSTM 时序特征提取器用于视频表情分类
- 实现 PLL 训练：候选标签消歧 + partial softmax loss
- 纯 Python 模拟联邦学习：N 个客户端本地训练 + FedAvg 服务器聚合
- 支持 WAR/UAR 评估指标
- 完整训练流程可在单机运行

**Non-Goals:**
- 真实分布式网络通信
- 生产级隐私保护（差分隐私、安全聚合等）
- 实时视频流推理
- 超过 DFEW 基准数据集的多数据集支持

## Decisions

### 决策 1: 联邦学习用纯 Python 模拟，不用 Flower

**选择**: 在单进程内循环模拟多个 Client 对象，通过 Python 对象方法调用代替网络通信。

**理由**: 降低环境依赖复杂度；Flower 需要 gRPC 网络栈；纯 Python 实现更易调试和修改。

**替代方案**: Flower（需要 gRPC）、PySyft（依赖复杂）、多进程模拟（增加同步复杂度）。

### 决策 2: 模型架构选 ResNet18 + GRU

**选择**: ResNet18 提取每帧空间特征，GRU 处理时序依赖，最终 FC 分类 7 类表情。

**理由**: 论文使用轻量 CNN + 时序模型；ResNet18 预训练权重可用；GRU 比 LSTM 参数更少，训练更快；符合论文描述的"dynamic FER"特点。

**替代方案**: ViT（计算量大）、3D-CNN（显存需求高）、纯 LSTM（空间特征弱）。

### 决策 3: PLL 消歧策略用置信度加权更新

**选择**: 初始化每个样本的候选标签等权重，训练中用模型预测概率加权更新伪标签置信度，loss 为置信度加权的 cross-entropy。

**理由**: 论文核心贡献是 PLL 训练，置信度更新是标准 PLL 方法（参考 PRODEN/LWC 等工作）；避免 hard label 分配的噪声积累。

**公式**:
```
loss = -sum_y w_y * log(p_y)   # 只对候选标签 y in Y_tilde 求和
w_y <- w_y * p_y / sum(w_y' * p_y' for y' in Y_tilde)  # 置信度更新
```

### 决策 4: FedAvg 聚合

**选择**: 标准 FedAvg——按本地数据量加权平均各客户端模型参数。

**理由**: 论文采用 FedAvg 作为聚合策略；实现简单，易于验证。

**公式**:
```
w_global = sum_k (n_k / N) * w_k
```

## Risks / Trade-offs

- **数据集获取风险** → DFEW 需申请，可用合成数据或公开小数据集（CK+48、Oulu-CASIA）先验证流程
- **模拟 FL 与真实 FL 差异** → 纯 Python 模拟无通信延迟，结果不代表真实分布式场景
- **PLL 候选标签构建** → 真实 PLL 数据需要标注，实验中可通过随机采样部分真实标签模拟候选集
- **GRU 序列长度** → 视频帧数不固定，需要截断/填充到固定长度（默认 16 帧）

## Migration Plan

无历史版本，直接从新建开始，按 tasks.md 顺序执行即可。

## Open Questions

- DFEW 数据集是否可获取？若不能，使用哪个替代数据集？
- 联邦学习客户端数量默认几个？（建议 5-10 个）
- 每轮联邦训练本地 epoch 数？（建议 5 epoch/轮）

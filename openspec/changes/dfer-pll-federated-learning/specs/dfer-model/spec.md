## ADDED Requirements

### Requirement: 时序特征提取
模型 SHALL 接受形状为 (B, T, C, H, W) 的视频帧序列（B=batch, T=帧数, C=3, H=W=112），使用 ResNet18 对每帧提取 512 维空间特征，再通过 GRU（hidden_size=256, num_layers=2）处理时序依赖，输出 256 维时序特征向量。

#### Scenario: 正常前向传播
- **WHEN** 输入 batch_size=4, T=16 帧的视频张量
- **THEN** 模型输出形状为 (4, 7) 的 logits，对应 7 类表情

#### Scenario: 可变帧数处理
- **WHEN** 输入帧数 T < 16（如 T=8）
- **THEN** 模型通过填充（padding）补齐到 16 帧后正常推理，不报错

### Requirement: 7 类表情分类
模型 SHALL 分类以下 7 种基本表情：happy(0), sad(1), angry(2), disgust(3), fear(4), surprise(5), neutral(6)。

#### Scenario: 推理输出类别
- **WHEN** 调用 `model.predict(frames)` 传入预处理后的视频帧
- **THEN** 返回 0-6 范围内的整数类别标签

### Requirement: 预训练权重加载
模型 SHALL 支持从 torchvision 加载 ResNet18 的 ImageNet 预训练权重用于特征提取器初始化。

#### Scenario: 加载预训练权重
- **WHEN** 初始化模型时 `pretrained=True`
- **THEN** ResNet18 backbone 使用 ImageNet 权重，GRU 和 FC 层随机初始化

### Requirement: 模型参数导出与加载
模型 SHALL 支持将 state_dict 导出为 Python 字典，并从字典加载，用于联邦学习参数传递。

#### Scenario: 参数导出
- **WHEN** 调用 `model.get_parameters()`
- **THEN** 返回包含所有层权重的 OrderedDict，可序列化

#### Scenario: 参数加载
- **WHEN** 调用 `model.set_parameters(params_dict)`
- **THEN** 模型权重更新为传入字典中的值，推理结果改变

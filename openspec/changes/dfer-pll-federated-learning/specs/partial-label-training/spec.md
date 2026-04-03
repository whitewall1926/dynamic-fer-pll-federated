## ADDED Requirements

### Requirement: 候选标签集表示
数据集 SHALL 为每个样本存储候选标签集 Y_tilde（一个包含至少 1 个类别索引的列表），真实标签包含在候选集中但训练时不可见。

#### Scenario: 候选标签集构建（模拟）
- **WHEN** 从完整标签数据集构建 PLL 数据集，噪声率 r（如 r=0.3）
- **THEN** 每个样本的候选集包含真实标签 + 随机采样的 ceil(7*r) 个其他类别

#### Scenario: 候选标签集访问
- **WHEN** 通过 DataLoader 加载一个 batch
- **THEN** 每个样本包含 (frames, candidate_labels_mask, sample_index)，candidate_labels_mask 为长度 7 的 0/1 向量

### Requirement: 置信度权重初始化
训练开始时 SHALL 为数据集中每个样本初始化置信度向量 w_i，在候选标签处均匀分配，非候选标签处为 0。

#### Scenario: 初始化置信度
- **WHEN** 构建 PLL 训练器时
- **THEN** 置信度矩阵 W 形状为 (N, 7)，每行在候选标签位置值为 1/|Y_tilde_i|，其余为 0

### Requirement: Partial Softmax Loss 计算
训练 SHALL 使用置信度加权的交叉熵损失，只对候选标签求和。

#### Scenario: Loss 计算
- **WHEN** 模型输出 logits p，样本候选标签掩码为 mask，置信度为 w
- **THEN** loss = -sum(w * mask * log(softmax(logits))) / batch_size

### Requirement: 置信度动态更新
每个 epoch 结束后 SHALL 根据模型当前预测概率更新置信度权重：w_y <- w_y * p_y / Z（Z 为归一化因子，只在候选标签范围内）。

#### Scenario: 置信度更新后变化
- **WHEN** 模型对某样本高置信预测类别 y=3
- **THEN** 该样本在类别 3 的置信度权重在下一 epoch 增大，其他候选标签权重减小

#### Scenario: 多轮后伪标签收敛
- **WHEN** 经过 20 个 epoch 训练
- **THEN** 超过 70% 的样本置信度权重最大值对应真实标签（消歧成功率）

### Requirement: PLL 训练循环
训练器 SHALL 实现标准训练循环：前向传播 → loss 计算 → 反向传播 → 优化器更新 → 置信度更新。

#### Scenario: 一个 epoch 训练
- **WHEN** 调用 `trainer.train_epoch(dataloader)`
- **THEN** 返回该 epoch 的平均 loss 值，模型参数已更新

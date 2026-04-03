## ADDED Requirements

### Requirement: 纯 Python 客户端模拟
联邦学习框架 SHALL 使用纯 Python 对象模拟多个客户端，不依赖任何联邦学习框架（Flower、PySyft 等），客户端间通过函数调用传递模型参数（Python dict）。

#### Scenario: 多客户端初始化
- **WHEN** 创建 `FederatedServer(num_clients=5, dataset=...)`
- **THEN** 服务器持有 5 个 `FederatedClient` 对象，每个客户端分配不重叠的数据子集

#### Scenario: 无网络依赖
- **WHEN** 运行完整联邦训练流程
- **THEN** 不调用任何网络 socket / gRPC / HTTP 接口，所有通信为 Python 函数调用

### Requirement: 客户端本地训练
每个客户端 SHALL 在本地数据上执行指定轮次的 PLL 训练，返回更新后的模型参数。

#### Scenario: 客户端本地训练
- **WHEN** 调用 `client.local_train(global_params, local_epochs=5)`
- **THEN** 客户端用全局参数初始化本地模型，在本地数据训练 5 个 epoch，返回更新后的 state_dict 和本地样本数

### Requirement: FedAvg 服务器聚合
服务器 SHALL 实现 FedAvg 算法：按各客户端本地数据量加权平均所有客户端的模型参数。

#### Scenario: FedAvg 参数聚合
- **WHEN** 服务器收到 K 个客户端的 (params_k, n_k) 对
- **THEN** 全局参数 w = sum_k (n_k / N) * w_k，其中 N = sum_k n_k

#### Scenario: 聚合后参数形状不变
- **WHEN** 执行聚合
- **THEN** 全局模型参数的每个张量形状与聚合前完全相同

### Requirement: 联邦训练轮次管理
服务器 SHALL 管理多轮联邦训练（communication rounds），每轮：广播全局参数 → 客户端本地训练 → 聚合更新 → 评估全局模型。

#### Scenario: 完整训练轮次
- **WHEN** 调用 `server.train(num_rounds=20)`
- **THEN** 执行 20 轮联邦训练，记录每轮全局验证集上的 WAR/UAR 指标

#### Scenario: 客户端子集参与
- **WHEN** 设置 `fraction_fit=0.8`（每轮随机选 80% 客户端参与）
- **THEN** 每轮随机选择 ceil(0.8 * num_clients) 个客户端参与训练

### Requirement: 联邦训练日志
服务器 SHALL 记录每轮训练的损失和准确率，支持输出到控制台和保存为 JSON 文件。

#### Scenario: 训练日志输出
- **WHEN** 每轮训练结束
- **THEN** 打印 "Round {r}: loss={loss:.4f}, WAR={war:.4f}, UAR={uar:.4f}"

## 1. 环境与项目结构

- [x] 1.1 创建项目目录结构：`src/models/`, `src/training/`, `src/federated/`, `src/data/`, `src/utils/`
- [x] 1.2 创建 `requirements.txt`，包含 torch, torchvision, opencv-python, numpy, tqdm, Pillow
- [x] 1.3 创建 `src/__init__.py` 及各子模块的 `__init__.py`

## 2. 数据管道（data-pipeline）

- [x] 2.1 实现 `src/data/video_loader.py`：视频帧均匀采样（默认 T=16），短视频填充
- [x] 2.2 实现 `src/data/face_detector.py`：OpenCV Haar Cascade 人脸检测与裁剪（fallback 到全帧）
- [x] 2.3 实现 `src/data/transforms.py`：图像 resize(112,112) + ImageNet 均值标准差归一化
- [x] 2.4 实现 `src/data/pll_dataset.py`：`PLLDataset` 类，支持目录结构加载 + 候选标签集生成（噪声率可配置）
- [x] 2.5 验证 DataLoader 输出形状：(B, T, 3, 112, 112) 帧张量，(B, 7) 候选掩码，(B,) 样本索引

## 3. DFER 模型（dfer-model）

- [x] 3.1 实现 `src/models/feature_extractor.py`：ResNet18 backbone，去掉原 FC 层，输出 512 维特征
- [x] 3.2 实现 `src/models/temporal_model.py`：GRU（hidden_size=256, num_layers=2）处理帧序列特征
- [x] 3.3 实现 `src/models/dfer_model.py`：组合 ResNet18 + GRU + FC(256→7)，实现 `get_parameters()` / `set_parameters()` 接口
- [x] 3.4 验证模型前向传播：输入 (4, 16, 3, 112, 112) → 输出 (4, 7)，无报错

## 4. 部分标签学习训练（partial-label-training）

- [x] 4.1 实现 `src/training/pll_loss.py`：置信度加权 partial softmax loss 计算函数
- [x] 4.2 实现 `src/training/confidence_update.py`：置信度矩阵动态更新逻辑（按模型预测概率加权）
- [x] 4.3 实现 `src/training/pll_trainer.py`：`PLLTrainer` 类，`train_epoch()` 方法，返回平均 loss
- [x] 4.4 实现 `src/utils/metrics.py`：WAR（加权准确率）和 UAR（非加权准确率）计算函数
- [x] 4.5 单机验证：在小型合成数据上运行 10 个 epoch，确认 loss 下降

## 5. 联邦学习框架（federated-learning-framework）

- [x] 5.1 实现 `src/federated/client.py`：`FederatedClient` 类，`local_train(global_params, local_epochs)` 方法，返回 (updated_params, num_samples)
- [x] 5.2 实现 `src/federated/aggregator.py`：`fedavg(client_results)` 函数，按数据量加权平均参数
- [x] 5.3 实现 `src/federated/server.py`：`FederatedServer` 类，管理多客户端、数据分发、多轮训练循环（`train(num_rounds)`），支持 `fraction_fit` 参数
- [x] 5.4 实现联邦训练日志：每轮输出 loss / WAR / UAR，保存到 `results/training_log.json`

## 6. 主训练脚本与实验

- [x] 6.1 实现 `train_federated.py`：入口脚本，读取配置（客户端数、轮次、本地 epoch、噪声率等），启动联邦训练
- [x] 6.2 实现 `train_standalone.py`：单机 PLL 训练脚本，用于对比基准
- [x] 6.3 实现 `evaluate.py`：加载训练好的模型，在测试集上计算 WAR/UAR
- [x] 6.4 创建 `config/default.yaml`：默认超参数配置（lr=1e-3, batch_size=8, num_clients=5, num_rounds=20, local_epochs=5, noise_rate=0.3, num_frames=16）
- [x] 6.5 端到端验证：使用合成数据运行完整联邦训练 5 轮，确认 WAR 指标正常输出

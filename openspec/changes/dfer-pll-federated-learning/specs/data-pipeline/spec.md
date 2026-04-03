## ADDED Requirements

### Requirement: 视频帧采样
数据管道 SHALL 从视频文件中均匀采样固定数量的帧（默认 T=16），输出形状为 (T, C, H, W) 的张量。

#### Scenario: 均匀帧采样
- **WHEN** 视频包含 N 帧，采样 T=16 帧
- **THEN** 从 N 帧中均匀选取 16 个时间步的帧，不重复，覆盖整个视频时长

#### Scenario: 短视频处理
- **WHEN** 视频帧数 N < T=16
- **THEN** 重复最后一帧进行尾部填充，直到达到 16 帧

### Requirement: 人脸检测与裁剪
数据管道 SHALL 使用 MTCNN 或 OpenCV Haar Cascade 检测每帧中的人脸，裁剪并 resize 到 112×112。

#### Scenario: 人脸检测成功
- **WHEN** 帧中存在清晰人脸
- **THEN** 裁剪人脸区域并 resize 到 (112, 112, 3)

#### Scenario: 人脸检测失败
- **WHEN** 帧中无法检测到人脸
- **THEN** 使用整帧 resize 到 (112, 112, 3) 作为 fallback，不抛出异常

### Requirement: 图像标准化
数据管道 SHALL 对每帧应用 ImageNet 均值和标准差归一化：mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]。

#### Scenario: 标准化输出范围
- **WHEN** 输入像素值在 [0, 255]
- **THEN** 标准化后张量值大致在 [-2.5, 2.5] 范围内

### Requirement: PLL 数据集加载
数据管道 SHALL 支持构建 PLLDataset，从标准数据集（DFEW 或目录结构视频数据）加载样本，并为每个样本生成候选标签集。

#### Scenario: 目录结构数据集加载
- **WHEN** 数据目录结构为 `data/{split}/{expression_class}/{video_name}.avi`
- **THEN** 自动解析类别标签，构建 (video_path, true_label) 列表

#### Scenario: 候选标签集生成
- **WHEN** 调用 `PLLDataset(data_dir, noise_rate=0.3, split='train')`
- **THEN** 每个样本的候选标签集包含真实标签，并随机添加噪声标签，噪声数量 = floor(6 * noise_rate)

### Requirement: DataLoader 兼容
PLLDataset SHALL 与 PyTorch DataLoader 兼容，__getitem__ 返回 (frames_tensor, candidate_mask, sample_idx)。

#### Scenario: DataLoader 批量加载
- **WHEN** 使用 DataLoader(dataset, batch_size=8, shuffle=True)
- **THEN** 每次迭代返回形状为 (8, 16, 3, 112, 112) 的帧张量，(8, 7) 的候选掩码，(8,) 的样本索引

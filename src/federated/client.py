"""联邦学习客户端（纯 Python 模拟，无网络通信）"""
import copy
from collections import OrderedDict
from typing import Tuple, Dict

import torch

from ..models.dfer_model import DFERModel
from ..training.pll_trainer import PLLTrainer


class FederatedClient:
    """
    联邦学习客户端。

    持有本地数据子集，接收全局参数后在本地训练，返回更新参数。
    所有通信通过 Python 函数调用模拟，无网络依赖。
    """

    def __init__(
        self,
        client_id: int,
        dataset,
        batch_size: int = 8,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = 'cpu',
    ):
        self.client_id = client_id
        self.dataset = dataset
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device
        self.num_samples = len(dataset)

    def local_train(
        self,
        global_params: OrderedDict,
        local_epochs: int = 5,
        num_classes: int = 7,
        pretrained: bool = False,
    ) -> Tuple[OrderedDict, int]:
        """
        用全局参数初始化本地模型，在本地数据训练 local_epochs 轮。

        Args:
            global_params: 全局模型 state_dict（OrderedDict，CPU tensor）
            local_epochs:  本地训练轮次
            num_classes:   分类数
            pretrained:    是否使用预训练权重（此处无效，用 global_params 覆盖）

        Returns:
            (updated_params, num_samples)
        """
        # 构建本地模型并加载全局参数
        model = DFERModel(num_classes=num_classes, pretrained=False)
        model.set_parameters(global_params)
        model.to(self.device)

        # 构建 PLL 训练器
        trainer = PLLTrainer(
            model=model,
            dataset=self.dataset,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            device=self.device,
        )

        # 本地训练
        for epoch in range(local_epochs):
            loss = trainer.train_epoch()

        updated_params = model.get_parameters()
        return updated_params, self.num_samples

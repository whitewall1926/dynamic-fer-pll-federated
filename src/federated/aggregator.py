"""FedAvg 参数聚合"""
from collections import OrderedDict
from typing import List, Tuple

import torch


def fedavg(client_results: List[Tuple[OrderedDict, int]]) -> OrderedDict:
    """
    FedAvg 算法：按本地数据量加权平均各客户端模型参数。

    公式: w_global = sum_k (n_k / N) * w_k
          其中 N = sum_k n_k

    Args:
        client_results: List of (state_dict, num_samples) from each client

    Returns:
        聚合后的全局 state_dict（OrderedDict）
    """
    if not client_results:
        raise ValueError("client_results is empty")

    total_samples = sum(n for _, n in client_results)
    if total_samples == 0:
        raise ValueError("Total samples is 0")

    # 初始化为零
    first_params, _ = client_results[0]
    aggregated = OrderedDict()
    for key in first_params:
        aggregated[key] = torch.zeros_like(first_params[key], dtype=torch.float32)

    # 加权求和
    for params, n in client_results:
        weight = n / total_samples
        for key in params:
            aggregated[key] += weight * params[key].float()

    return aggregated

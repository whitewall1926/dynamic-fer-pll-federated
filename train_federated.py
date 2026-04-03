"""联邦学习训练入口脚本"""
import argparse
import os
import yaml
import torch
import random
import numpy as np

from src.data.pll_dataset import PLLDataset, SyntheticPLLDataset
from src.federated.server import FederatedServer


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='DFER + PLL + Federated Learning Training')
    parser.add_argument('--config', default='config/default.yaml', help='配置文件路径')
    parser.add_argument('--data_dir', default=None, help='数据集根目录（覆盖配置文件）')
    parser.add_argument('--num_rounds', type=int, default=None, help='联邦训练轮次')
    parser.add_argument('--num_clients', type=int, default=None, help='客户端数量')
    parser.add_argument('--local_epochs', type=int, default=None, help='本地训练 epoch 数')
    parser.add_argument('--device', default=None, help='计算设备（cpu/cuda）')
    parser.add_argument('--synthetic', action='store_true', help='使用合成数据（无需真实数据集）')
    parser.add_argument('--num_samples', type=int, default=200, help='合成数据样本数')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.config)

    # 命令行参数覆盖配置文件
    if args.data_dir:
        cfg['data']['data_dir'] = args.data_dir
    if args.num_rounds:
        cfg['federated']['num_rounds'] = args.num_rounds
    if args.num_clients:
        cfg['federated']['num_clients'] = args.num_clients
    if args.local_epochs:
        cfg['federated']['local_epochs'] = args.local_epochs
    if args.device:
        cfg['training']['device'] = args.device

    device = cfg['training']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA 不可用，回退到 CPU")
        device = 'cpu'

    print("=" * 50)
    print("DFER + PLL + Federated Learning")
    print(f"  clients    : {cfg['federated']['num_clients']}")
    print(f"  rounds     : {cfg['federated']['num_rounds']}")
    print(f"  local_epochs: {cfg['federated']['local_epochs']}")
    print(f"  noise_rate : {cfg['data']['noise_rate']}")
    print(f"  device     : {device}")
    print("=" * 50)

    # 加载数据集
    if args.synthetic or not os.path.isdir(cfg['data']['data_dir']):
        print("使用合成数据集...")
        n_train = args.num_samples
        n_val = max(20, n_train // 5)
        dataset_train = SyntheticPLLDataset(
            num_samples=n_train,
            num_frames=cfg['data']['num_frames'],
            noise_rate=cfg['data']['noise_rate'],
        )
        dataset_val = SyntheticPLLDataset(
            num_samples=n_val,
            num_frames=cfg['data']['num_frames'],
            noise_rate=0.0,
        )
    else:
        dataset_train = PLLDataset(
            data_dir=cfg['data']['data_dir'],
            split='train',
            num_frames=cfg['data']['num_frames'],
            noise_rate=cfg['data']['noise_rate'],
            use_face_detector=cfg['data']['use_face_detector'],
        )
        dataset_val = PLLDataset(
            data_dir=cfg['data']['data_dir'],
            split='val',
            num_frames=cfg['data']['num_frames'],
            noise_rate=0.0,
        )

    print(f"训练集: {len(dataset_train)} 样本")
    print(f"验证集: {len(dataset_val)} 样本\n")

    # 创建联邦服务器并训练
    server = FederatedServer(
        dataset_train=dataset_train,
        dataset_val=dataset_val,
        num_clients=cfg['federated']['num_clients'],
        batch_size=cfg['data']['batch_size'],
        lr=cfg['training']['lr'],
        weight_decay=cfg['training']['weight_decay'],
        device=device,
        num_classes=cfg['model']['num_classes'],
        results_dir=cfg['results']['results_dir'],
    )

    server.train(
        num_rounds=cfg['federated']['num_rounds'],
        local_epochs=cfg['federated']['local_epochs'],
        fraction_fit=cfg['federated']['fraction_fit'],
    )

    server.save_model(os.path.join(cfg['results']['results_dir'], 'global_model.pth'))
    print("\n训练完成！")


if __name__ == '__main__':
    main()

"""单机 PLL 训练脚本（对比基准）"""
import argparse
import os
import yaml
import torch
import random
import numpy as np

from src.data.pll_dataset import PLLDataset, SyntheticPLLDataset
from src.models.dfer_model import DFERModel
from src.training.pll_trainer import PLLTrainer
from src.utils.metrics import evaluate_model


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(description='DFER + PLL Standalone Training')
    parser.add_argument('--config', default='config/default.yaml')
    parser.add_argument('--epochs', type=int, default=20, help='训练总 epoch 数')
    parser.add_argument('--device', default=None)
    parser.add_argument('--synthetic', action='store_true', help='使用合成数据')
    parser.add_argument('--num_samples', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.config)

    device = args.device or cfg['training']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    print(f"单机 PLL 训练 | epochs={args.epochs} | device={device}")

    if args.synthetic or not os.path.isdir(cfg['data']['data_dir']):
        print("使用合成数据集...")
        dataset_train = SyntheticPLLDataset(
            num_samples=args.num_samples,
            num_frames=cfg['data']['num_frames'],
            noise_rate=cfg['data']['noise_rate'],
        )
        dataset_val = SyntheticPLLDataset(
            num_samples=max(20, args.num_samples // 5),
            num_frames=cfg['data']['num_frames'],
            noise_rate=0.0,
        )
    else:
        dataset_train = PLLDataset(
            data_dir=cfg['data']['data_dir'], split='train',
            num_frames=cfg['data']['num_frames'],
            noise_rate=cfg['data']['noise_rate'],
        )
        dataset_val = PLLDataset(
            data_dir=cfg['data']['data_dir'], split='val',
            num_frames=cfg['data']['num_frames'], noise_rate=0.0,
        )

    model = DFERModel(
        num_classes=cfg['model']['num_classes'],
        pretrained=cfg['model']['pretrained'],
    )

    trainer = PLLTrainer(
        model=model,
        dataset=dataset_train,
        batch_size=cfg['data']['batch_size'],
        lr=cfg['training']['lr'],
        weight_decay=cfg['training']['weight_decay'],
        device=device,
    )

    best_war = 0.0
    os.makedirs(cfg['results']['results_dir'], exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        loss = trainer.train_epoch()
        war, uar = evaluate_model(model, dataset_val, device=device,
                                  num_classes=cfg['model']['num_classes'])
        print(f"Epoch {epoch:3d}/{args.epochs} | loss={loss:.4f} | WAR={war:.4f} | UAR={uar:.4f}")

        if war > best_war:
            best_war = war
            torch.save(model.state_dict(),
                       os.path.join(cfg['results']['results_dir'], 'best_standalone_model.pth'))

    print(f"\n最佳 WAR: {best_war:.4f}")
    print("训练完成！")


if __name__ == '__main__':
    main()

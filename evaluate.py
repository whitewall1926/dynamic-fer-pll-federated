"""模型评估脚本"""
import argparse
import os
import yaml
import torch

from src.data.pll_dataset import PLLDataset, SyntheticPLLDataset
from src.models.dfer_model import DFERModel
from src.utils.metrics import evaluate_model, compute_war_uar


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='DFER Model Evaluation')
    parser.add_argument('--config', default='config/default.yaml')
    parser.add_argument('--model_path', required=True, help='模型权重文件路径 (.pth)')
    parser.add_argument('--split', default='test', help='评估数据集划分：test / val')
    parser.add_argument('--device', default=None)
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--num_samples', type=int, default=100)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = args.device or cfg['training']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    # 加载模型
    model = DFERModel(num_classes=cfg['model']['num_classes'], pretrained=False)
    state_dict = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    print(f"模型已加载: {args.model_path}")

    # 加载数据集
    if args.synthetic or not os.path.isdir(cfg['data']['data_dir']):
        dataset = SyntheticPLLDataset(
            num_samples=args.num_samples,
            num_frames=cfg['data']['num_frames'],
            noise_rate=0.0,
        )
    else:
        dataset = PLLDataset(
            data_dir=cfg['data']['data_dir'],
            split=args.split,
            num_frames=cfg['data']['num_frames'],
            noise_rate=0.0,
        )

    print(f"评估集: {len(dataset)} 样本")

    war, uar = evaluate_model(
        model, dataset,
        batch_size=cfg['data']['batch_size'],
        device=device,
        num_classes=cfg['model']['num_classes'],
    )

    print(f"\n{'='*30}")
    print(f"WAR (Weighted Accuracy Rate): {war:.4f} ({war*100:.2f}%)")
    print(f"UAR (Unweighted Accuracy Rate): {uar:.4f} ({uar*100:.2f}%)")
    print(f"{'='*30}")


if __name__ == '__main__':
    main()

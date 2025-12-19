"""
主入口文件

提供统一的命令行接口用于训练和评估模型
"""
import argparse
import os

from config import get_config, update_config
from train import train as train_model
from evaluate import evaluate, load_checkpoint, print_metrics, compare_with_baseline
from data import create_dataloaders
from models import ZeroShotTower, RankingTower


def main():
    parser = argparse.ArgumentParser(
        description='MAIL+ Recommendation System with Counterfactual Learning'
    )

    # 主要操作
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'eval', 'train_eval'],
                        help='Mode: train, eval, or train_eval')

    # 数据相关
    parser.add_argument('--data-path', type=str, default='./data/ml-100k/',
                        help='Path to ML-100K dataset')
    parser.add_argument('--cold-start-threshold', type=int, default=5,
                        help='Threshold for cold-start users (interactions <= threshold)')

    # 模型相关
    parser.add_argument('--embedding-dim', type=int, default=32,
                        help='Embedding dimension')
    parser.add_argument('--hidden-dim', type=int, default=512,
                        help='Hidden dimension')

    # 训练相关
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr-zst', type=float, default=0.001,
                        help='Learning rate for Zero-Shot Tower')
    parser.add_argument('--lr-rt', type=float, default=0.001,
                        help='Learning rate for Ranking Tower')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate')

    # 损失权重
    parser.add_argument('--lambda-mmd', type=float, default=1.0,
                        help='Weight for MMD loss')
    parser.add_argument('--lambda-contrast', type=float, default=1.0,
                        help='Weight for contrastive loss')

    # 反事实生成
    parser.add_argument('--concept-replace-ratio', type=float, default=0.5,
                        help='Concept replacement ratio')
    parser.add_argument('--memory-queue-size', type=int, default=1024,
                        help='Memory queue size')
    parser.add_argument('--temperature', type=float, default=0.1,
                        help='Temperature for contrastive loss')

    # 评估相关
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint file for evaluation')
    parser.add_argument('--compare-baseline', action='store_true',
                        help='Compare with baseline results')
    parser.add_argument('--save-results', action='store_true',
                        help='Save evaluation results to JSON')

    # 其他
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to use')

    args = parser.parse_args()

    # 获取默认配置
    config = get_config()

    # 根据命令行参数更新配置
    updates = {}
    if args.data_path:
        updates['data_path'] = args.data_path
    if args.cold_start_threshold:
        updates['cold_start_threshold'] = args.cold_start_threshold
    if args.embedding_dim:
        updates['embedding_dim'] = args.embedding_dim
    if args.hidden_dim:
        updates['hidden_dim'] = args.hidden_dim
    if args.batch_size:
        updates['batch_size'] = args.batch_size
    if args.epochs:
        updates['epochs'] = args.epochs
    if args.lr_zst:
        updates['learning_rate_zst'] = args.lr_zst
    if args.lr_rt:
        updates['learning_rate_rt'] = args.lr_rt
    if args.dropout:
        updates['dropout'] = args.dropout
    if args.lambda_mmd:
        updates['lambda_mmd'] = args.lambda_mmd
    if args.lambda_contrast:
        updates['lambda_contrast'] = args.lambda_contrast
    if args.concept_replace_ratio:
        updates['concept_replace_ratio'] = args.concept_replace_ratio
    if args.memory_queue_size:
        updates['memory_queue_size'] = args.memory_queue_size
    if args.temperature:
        updates['temperature'] = args.temperature
    if args.seed:
        updates['seed'] = args.seed

    # 设备设置
    if args.device == 'auto':
        import torch
        updates['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        updates['device'] = args.device

    update_config(updates)

    # 打印配置
    print_config(config)

    # 执行相应的操作
    if args.mode == 'train':
        print("\n🚀 Starting training...\n")
        train_model(config)

    elif args.mode == 'eval':
        print("\n📊 Starting evaluation...\n")
        run_evaluation(config, args)

    elif args.mode == 'train_eval':
        print("\n🚀 Starting training and evaluation...\n")

        # 训练
        train_model(config)

        # 评估
        print("\n" + "="*60)
        print("Training completed! Starting evaluation on test set...")
        print("="*60 + "\n")
        run_evaluation(config, args)


def print_config(config):
    """打印配置信息"""
    print("\n" + "="*60)
    print("Configuration")
    print("="*60)

    print(f"\n📁 Data:")
    print(f"  Dataset: {config['dataset']}")
    print(f"  Data path: {config['data_path']}")
    print(f"  Cold-start threshold: {config['cold_start_threshold']}")

    print(f"\n🏗️  Model:")
    print(f"  Embedding dim: {config['embedding_dim']}")
    print(f"  Hidden dim: {config['hidden_dim']}")
    print(f"  Encoder dims: {config['encoder_dims']}")
    print(f"  Decoder dims: {config['decoder_dims']}")

    print(f"\n🎓 Training:")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Epochs: {config['epochs']}")
    print(f"  LR (ZST): {config['learning_rate_zst']}")
    print(f"  LR (RT): {config['learning_rate_rt']}")
    print(f"  Dropout: {config['dropout']}")

    print(f"\n⚖️  Loss weights:")
    print(f"  λ_mmd: {config['lambda_mmd']}")
    print(f"  λ_contrast: {config['lambda_contrast']}")

    print(f"\n🔄 Counterfactual:")
    print(f"  Concept replace ratio: {config['concept_replace_ratio']}")
    print(f"  Memory queue size: {config['memory_queue_size']}")
    print(f"  Temperature: {config['temperature']}")

    print(f"\n💻 Device: {config['device']}")
    print(f"🎲 Random seed: {config['seed']}")

    print("\n" + "="*60 + "\n")


def run_evaluation(config, args):
    """运行评估"""
    import torch

    # 确定checkpoint路径
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = os.path.join(config['checkpoint_dir'], 'best_model.pth')

    # 创建数据加载器
    print("Creating dataloaders...")
    _, _, test_loader, data_processor, _ = create_dataloaders(config)

    # 创建模型
    print("Creating models...")
    device = config['device']

    zero_shot_tower = ZeroShotTower(
        config,
        num_users=data_processor.num_users,
        num_items=data_processor.num_items,
        num_genres=data_processor.num_genres
    ).to(device)

    ranking_tower = RankingTower(
        config,
        num_users=data_processor.num_users,
        num_items=data_processor.num_items,
        num_genres=data_processor.num_genres
    ).to(device)

    # 加载checkpoint
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        load_checkpoint(checkpoint_path, zero_shot_tower, ranking_tower)
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Evaluating with randomly initialized model...")

    # 评估
    print("\nEvaluating on test set...")
    test_metrics = evaluate(zero_shot_tower, ranking_tower, test_loader, config)

    # 打印结果
    print_metrics(test_metrics, title="Test Set Results")

    # 与baseline对比
    if args.compare_baseline:
        compare_with_baseline(test_metrics)

    # 保存结果
    if args.save_results:
        import json
        results_path = os.path.join(config['checkpoint_dir'], 'test_results.json')
        with open(results_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        print(f"\n✓ Results saved to {results_path}")


if __name__ == '__main__':
    main()

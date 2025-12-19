"""
评估脚本

在测试集上评估模型性能，分别报告冷启动和热启动用户的指标
"""
import os
import torch
from tqdm import tqdm
import argparse

from config import get_config
from data import create_dataloaders
from models import ZeroShotTower, RankingTower
from utils import MetricsTracker


def evaluate(zero_shot_tower, ranking_tower, test_loader, config):
    """
    在测试集上评估

    Args:
        zero_shot_tower: Zero-Shot Tower模型
        ranking_tower: Ranking Tower模型
        test_loader: 测试数据加载器
        config: 配置字典

    Returns:
        dict: 测试指标
    """
    zero_shot_tower.eval()
    ranking_tower.eval()

    device = config['device']
    metrics_tracker = MetricsTracker()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            # 将数据移到设备
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)

            # 分离冷启动和热启动用户
            is_cold_start = batch['is_cold_start']
            hot_start_mask = ~is_cold_start

            # 为冷启动用户生成虚拟行为
            if is_cold_start.sum() > 0:
                cold_batch = {}
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        cold_batch[key] = batch[key][is_cold_start]

                virtual_behavior = zero_shot_tower.generate_virtual_behavior(cold_batch)

                batch['behavior_vector'] = torch.zeros(
                    batch['user_idx'].size(0),
                    zero_shot_tower.dual_autoencoder.num_items
                ).to(device)
                batch['behavior_vector'][is_cold_start] = virtual_behavior

            # 为热启动用户去噪行为
            if hot_start_mask.sum() > 0:
                hot_batch = {}
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        hot_batch[key] = batch[key][hot_start_mask]

                target_item_embedding = zero_shot_tower.dual_autoencoder.item_embedding(
                    hot_batch['item_idx']
                )

                denoised_behavior = zero_shot_tower.denoise_behavior(
                    hot_batch, target_item_embedding
                )

                if 'behavior_vector' not in batch:
                    batch['behavior_vector'] = torch.zeros(
                        batch['user_idx'].size(0),
                        zero_shot_tower.dual_autoencoder.num_items
                    ).to(device)
                batch['behavior_vector'][hot_start_mask] = denoised_behavior

            # Ranking Tower预测
            user_attrs = {
                'user_idx': batch['user_idx'],
                'age': batch['age'],
                'gender': batch['gender'],
                'occupation': batch['occupation'],
            }

            predictions = ranking_tower(
                user_attrs,
                batch['behavior_vector'],
                batch['item_idx'],
                batch['item_genres']
            )

            # 更新指标
            metrics_tracker.update(
                predictions,
                batch['label'],
                batch['user_idx'],
                batch['is_cold_start']
            )

    # 计算指标
    metrics = metrics_tracker.compute(k_values=config['eval_k'])

    return metrics


def load_checkpoint(checkpoint_path, zero_shot_tower, ranking_tower):
    """
    加载模型checkpoint

    Args:
        checkpoint_path (str): checkpoint路径
        zero_shot_tower: Zero-Shot Tower模型
        ranking_tower: Ranking Tower模型

    Returns:
        dict: checkpoint信息
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    zero_shot_tower.load_state_dict(checkpoint['zero_shot_tower_state_dict'])
    ranking_tower.load_state_dict(checkpoint['ranking_tower_state_dict'])

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    return checkpoint


def print_metrics(metrics, title="Metrics"):
    """
    打印指标

    Args:
        metrics (dict): 指标字典
        title (str): 标题
    """
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")

    print(f"\n📊 Cold-Start Users:")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*32}")
    for metric, value in metrics['cold_start'].items():
        print(f"  {metric:<20} {value:>10.4f}")

    print(f"\n📊 Hot-Start Users:")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*32}")
    for metric, value in metrics['hot_start'].items():
        print(f"  {metric:<20} {value:>10.4f}")

    # 计算平均值
    print(f"\n📊 Average (Cold + Hot):")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*32}")
    for metric in metrics['cold_start'].keys():
        avg_value = (metrics['cold_start'][metric] + metrics['hot_start'][metric]) / 2
        print(f"  {metric:<20} {avg_value:>10.4f}")

    print(f"\n{'='*60}\n")


def compare_with_baseline(metrics, baseline_metrics=None):
    """
    与baseline对比

    Args:
        metrics (dict): 当前模型指标
        baseline_metrics (dict, optional): baseline指标
    """
    if baseline_metrics is None:
        # 假设的MAIL-Base baseline（根据论文预期）
        baseline_metrics = {
            'cold_start': {
                'auc': 0.70,
                'ndcg@10': 0.25,
                'recall@10': 0.15,
            },
            'hot_start': {
                'auc': 0.75,
                'ndcg@10': 0.30,
                'recall@10': 0.20,
            }
        }

    print(f"\n{'='*60}")
    print("Improvement over Baseline")
    print(f"{'='*60}")

    print(f"\n📈 Cold-Start Users:")
    print(f"  {'Metric':<20} {'Baseline':>10} {'Ours':>10} {'Improvement':>12}")
    print(f"  {'-'*54}")
    for metric in ['auc', 'ndcg@10', 'recall@10']:
        if metric in metrics['cold_start'] and metric in baseline_metrics['cold_start']:
            baseline = baseline_metrics['cold_start'][metric]
            ours = metrics['cold_start'][metric]
            improvement = ((ours - baseline) / baseline) * 100
            print(f"  {metric:<20} {baseline:>10.4f} {ours:>10.4f} {improvement:>11.2f}%")

    print(f"\n📈 Hot-Start Users:")
    print(f"  {'Metric':<20} {'Baseline':>10} {'Ours':>10} {'Improvement':>12}")
    print(f"  {'-'*54}")
    for metric in ['auc', 'ndcg@10', 'recall@10']:
        if metric in metrics['hot_start'] and metric in baseline_metrics['hot_start']:
            baseline = baseline_metrics['hot_start'][metric]
            ours = metrics['hot_start'][metric]
            improvement = ((ours - baseline) / baseline) * 100
            print(f"  {metric:<20} {baseline:>10.4f} {ours:>10.4f} {improvement:>11.2f}%")

    print(f"\n{'='*60}\n")


def main(args):
    """主函数"""
    config = get_config()

    # 如果提供了checkpoint路径，更新config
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
        print(f"Results saved to {results_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate recommendation model')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint file')
    parser.add_argument('--compare-baseline', action='store_true',
                        help='Compare with baseline results')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to JSON file')

    args = parser.parse_args()
    main(args)

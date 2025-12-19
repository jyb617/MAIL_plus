"""
训练脚本

实现双优化器训练策略（参考MAIL Algorithm 1）
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

from config import get_config
from data import create_dataloaders
from models import ZeroShotTower, RankingTower
from models.loss_functions import zero_shot_tower_loss, ranking_tower_loss
from utils import MetricsTracker


def set_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_epoch(zero_shot_tower, ranking_tower, train_loader,
                optimizer_zst, optimizer_rt, propensity_calculator,
                config, epoch):
    """
    训练一个epoch

    Args:
        zero_shot_tower: Zero-Shot Tower模型
        ranking_tower: Ranking Tower模型
        train_loader: 训练数据加载器
        optimizer_zst: Zero-Shot Tower优化器
        optimizer_rt: Ranking Tower优化器
        propensity_calculator: Propensity score计算器
        config: 配置字典
        epoch: 当前epoch

    Returns:
        dict: 包含各项损失的字典
    """
    zero_shot_tower.train()
    ranking_tower.train()

    device = config['device']
    total_losses = {
        'zst_total': 0.0,
        'zst_attr_recon': 0.0,
        'zst_behavior_recon': 0.0,
        'zst_mmd': 0.0,
        'zst_contrastive': 0.0,
        'rt_loss': 0.0,
    }

    num_batches = 0

    for batch_idx, batch in enumerate(tqdm(train_loader, desc=f'Epoch {epoch}')):
        # 将数据移到设备
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)

        # 分离冷启动和热启动用户
        is_cold_start = batch['is_cold_start']
        hot_start_mask = ~is_cold_start

        # ========== 1. Zero-Shot Tower训练 ==========
        # 仅在热启动用户上训练（因为需要behavior数据）
        if hot_start_mask.sum() > 0:
            # 创建热启动用户的batch
            hot_batch = {}
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    hot_batch[key] = batch[key][hot_start_mask]
                else:
                    hot_batch[key] = [batch[key][i] for i in range(len(batch[key])) if hot_start_mask[i]]

            # 获取propensity scores
            propensity_scores = propensity_calculator.get_propensity_for_batch(
                hot_batch['user_idx'].cpu().numpy(),
                hot_batch['item_idx'].cpu().numpy()
            )
            propensity_scores = torch.tensor(propensity_scores, dtype=torch.float32).to(device)

            # 计算Zero-Shot Tower损失
            zst_losses = zero_shot_tower_loss(
                zero_shot_tower, hot_batch, propensity_scores, config
            )

            # 反向传播
            optimizer_zst.zero_grad()
            zst_losses['total'].backward()
            optimizer_zst.step()

            # 更新反事实概念的memory queue
            zero_shot_tower.update_memory_queue(hot_batch)

            # 累积损失
            for key, value in zst_losses.items():
                if key != 'total':
                    total_losses[f'zst_{key}'] += value.item()
                else:
                    total_losses['zst_total'] += value.item()

        # ========== 2. 为所有用户生成/去噪行为 ==========
        with torch.no_grad():
            # 为冷启动用户生成虚拟行为
            if is_cold_start.sum() > 0:
                cold_batch = {}
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        cold_batch[key] = batch[key][is_cold_start]

                virtual_behavior = zero_shot_tower.generate_virtual_behavior(cold_batch)

                # 更新batch中的behavior
                # 注意：这里我们需要将virtual_behavior填充到batch['behavior']
                # 但由于结构不同，我们使用behavior_vector字段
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

                # 获取目标物品嵌入
                target_item_embedding = zero_shot_tower.dual_autoencoder.item_embedding(
                    hot_batch['item_idx']
                )

                # 去噪
                denoised_behavior = zero_shot_tower.denoise_behavior(
                    hot_batch, target_item_embedding
                )

                # 更新batch中的behavior
                if 'behavior_vector' not in batch:
                    batch['behavior_vector'] = torch.zeros(
                        batch['user_idx'].size(0),
                        zero_shot_tower.dual_autoencoder.num_items
                    ).to(device)
                batch['behavior_vector'][hot_start_mask] = denoised_behavior

        # ========== 3. Ranking Tower训练 ==========
        # 准备用户属性
        user_attrs = {
            'user_idx': batch['user_idx'],
            'age': batch['age'],
            'gender': batch['gender'],
            'occupation': batch['occupation'],
        }

        # 前向传播
        predictions = ranking_tower(
            user_attrs,
            batch['behavior_vector'],
            batch['item_idx'],
            batch['item_genres']
        )

        # 计算损失
        rt_loss = ranking_tower_loss(predictions, batch['label'])

        # 反向传播
        optimizer_rt.zero_grad()
        rt_loss.backward()
        optimizer_rt.step()

        # 累积损失
        total_losses['rt_loss'] += rt_loss.item()
        num_batches += 1

        # 定期打印日志
        if (batch_idx + 1) % config['log_interval'] == 0:
            avg_zst_loss = total_losses['zst_total'] / num_batches if total_losses['zst_total'] > 0 else 0
            avg_rt_loss = total_losses['rt_loss'] / num_batches
            print(f"Batch [{batch_idx + 1}/{len(train_loader)}] - "
                  f"ZST Loss: {avg_zst_loss:.4f}, RT Loss: {avg_rt_loss:.4f}")

    # 计算平均损失
    for key in total_losses:
        total_losses[key] /= num_batches

    return total_losses


def validate(zero_shot_tower, ranking_tower, val_loader, config):
    """
    验证

    Args:
        zero_shot_tower: Zero-Shot Tower模型
        ranking_tower: Ranking Tower模型
        val_loader: 验证数据加载器
        config: 配置字典

    Returns:
        dict: 验证指标
    """
    zero_shot_tower.eval()
    ranking_tower.eval()

    device = config['device']
    metrics_tracker = MetricsTracker()

    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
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


def train(config):
    """
    完整训练流程

    Args:
        config (dict): 配置字典
    """
    # 设置随机种子
    set_seed(config['seed'])

    # 创建数据加载器
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader, data_processor, propensity_calculator = \
        create_dataloaders(config)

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

    # 创建优化器
    optimizer_zst = optim.Adam(
        zero_shot_tower.parameters(),
        lr=config['learning_rate_zst'],
        weight_decay=config['weight_decay']
    )

    optimizer_rt = optim.Adam(
        ranking_tower.parameters(),
        lr=config['learning_rate_rt'],
        weight_decay=config['weight_decay']
    )

    # 训练循环
    best_val_auc = 0.0
    best_epoch = 0

    for epoch in range(1, config['epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{config['epochs']}")
        print(f"{'='*50}")

        # 训练
        train_losses = train_epoch(
            zero_shot_tower, ranking_tower, train_loader,
            optimizer_zst, optimizer_rt, propensity_calculator,
            config, epoch
        )

        print(f"\nTrain Losses:")
        print(f"  ZST Total: {train_losses['zst_total']:.4f}")
        print(f"  RT Loss: {train_losses['rt_loss']:.4f}")

        # 验证
        val_metrics = validate(zero_shot_tower, ranking_tower, val_loader, config)

        print(f"\nValidation Metrics:")
        print(f"  Cold-Start Users:")
        for metric, value in val_metrics['cold_start'].items():
            print(f"    {metric}: {value:.4f}")
        print(f"  Hot-Start Users:")
        for metric, value in val_metrics['hot_start'].items():
            print(f"    {metric}: {value:.4f}")

        # 保存最佳模型
        avg_val_auc = (val_metrics['cold_start']['auc'] + val_metrics['hot_start']['auc']) / 2
        if avg_val_auc > best_val_auc:
            best_val_auc = avg_val_auc
            best_epoch = epoch

            # 保存模型
            os.makedirs(config['checkpoint_dir'], exist_ok=True)
            torch.save({
                'epoch': epoch,
                'zero_shot_tower_state_dict': zero_shot_tower.state_dict(),
                'ranking_tower_state_dict': ranking_tower.state_dict(),
                'optimizer_zst_state_dict': optimizer_zst.state_dict(),
                'optimizer_rt_state_dict': optimizer_rt.state_dict(),
                'val_metrics': val_metrics,
            }, os.path.join(config['checkpoint_dir'], 'best_model.pth'))

            print(f"\n✓ Best model saved! (AUC: {best_val_auc:.4f})")

    print(f"\n{'='*50}")
    print(f"Training completed!")
    print(f"Best validation AUC: {best_val_auc:.4f} (Epoch {best_epoch})")
    print(f"{'='*50}")

    return zero_shot_tower, ranking_tower


if __name__ == '__main__':
    config = get_config()
    train(config)

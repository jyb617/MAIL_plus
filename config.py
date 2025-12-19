"""
Configuration file for the improved recommendation system
"""
import torch

config = {
    # ========== 数据相关 ==========
    'dataset': 'ml-100k',
    'data_path': './data/ml-100k/',
    'cold_start_threshold': 5,  # 交互数≤5视为冷启动

    # 数据划分比例
    'train_ratio': 0.8,
    'val_ratio': 0.1,
    'test_ratio': 0.1,

    # ========== 网络结构 ==========
    'embedding_dim': 32,
    'hidden_dim': 512,
    'encoder_dims': [1024, 512, 512],  # Encoder的MLP层维度
    'decoder_dims': [512, 1024],        # Decoder的MLP层维度
    'ranking_dims': [512, 256, 128],    # Ranking Tower的MLP层维度

    # ========== 训练参数 ==========
    'batch_size': 256,
    'learning_rate_zst': 0.001,  # Zero-Shot Tower学习率
    'learning_rate_rt': 0.001,   # Ranking Tower学习率
    'epochs': 50,
    'dropout': 0.5,
    'weight_decay': 1e-5,  # L2正则化

    # ========== 损失函数权重 ==========
    'lambda_mmd': 1.0,        # MMD损失权重
    'lambda_contrast': 1.0,   # 对比损失权重

    # ========== Propensity Score ==========
    'eta': 0.3,  # DR-VAE中的η参数
    'epsilon': 1e-6,  # 数值稳定性小常数

    # ========== 对比学习 ==========
    'temperature': 0.1,  # 温度超参数τ
    'num_negatives': 5,  # 负样本数量

    # ========== 反事实生成 ==========
    'concept_replace_ratio': 0.5,  # 替换50%的概念
    'memory_queue_size': 1024,     # FIFO队列大小

    # ========== 设备 ==========
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,  # DataLoader的worker数量

    # ========== 日志和保存 ==========
    'log_interval': 100,  # 每100个batch打印一次日志
    'save_interval': 5,   # 每5个epoch保存一次模型
    'checkpoint_dir': './checkpoints/',
    'log_dir': './logs/',

    # ========== 评估 ==========
    'eval_k': [10, 20],  # 计算NDCG@K和Recall@K的K值

    # ========== 其他 ==========
    'seed': 42,  # 随机种子
}


def get_config():
    """获取配置字典"""
    return config


def update_config(updates):
    """更新配置

    Args:
        updates (dict): 要更新的配置项
    """
    config.update(updates)

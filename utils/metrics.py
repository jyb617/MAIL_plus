"""
评估指标模块

包含：
1. AUC (Area Under ROC Curve)
2. NDCG@K (Normalized Discounted Cumulative Gain)
3. Recall@K
4. Precision@K
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def compute_auc(predictions, labels):
    """
    计算AUC

    Args:
        predictions (np.ndarray or torch.Tensor): 预测分数
        labels (np.ndarray or torch.Tensor): 真实标签（0或1）

    Returns:
        float: AUC分数
    """
    # 转换为numpy
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().detach().numpy()

    try:
        auc = roc_auc_score(labels, predictions)
    except ValueError:
        # 如果只有一个类别，返回0
        auc = 0.0

    return auc


def compute_ndcg_at_k(predictions, labels, k=10):
    """
    计算NDCG@K

    Args:
        predictions (np.ndarray): 预测分数 [num_samples]
        labels (np.ndarray): 真实标签 [num_samples]
        k (int): Top-K

    Returns:
        float: NDCG@K分数
    """
    # 转换为numpy
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().detach().numpy()

    # 按预测分数排序
    sorted_indices = np.argsort(predictions)[::-1]
    sorted_labels = labels[sorted_indices]

    # 计算DCG@K
    dcg = 0.0
    for i in range(min(k, len(sorted_labels))):
        dcg += (2 ** sorted_labels[i] - 1) / np.log2(i + 2)

    # 计算IDCG@K（理想情况）
    ideal_labels = np.sort(labels)[::-1]
    idcg = 0.0
    for i in range(min(k, len(ideal_labels))):
        idcg += (2 ** ideal_labels[i] - 1) / np.log2(i + 2)

    # 避免除零
    if idcg == 0:
        return 0.0

    ndcg = dcg / idcg
    return ndcg


def compute_recall_at_k(predictions, labels, k=10):
    """
    计算Recall@K

    Args:
        predictions (np.ndarray): 预测分数
        labels (np.ndarray): 真实标签（0或1）
        k (int): Top-K

    Returns:
        float: Recall@K分数
    """
    # 转换为numpy
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().detach().numpy()

    # 正样本总数
    num_positive = labels.sum()
    if num_positive == 0:
        return 0.0

    # Top-K预测
    top_k_indices = np.argsort(predictions)[::-1][:k]
    top_k_labels = labels[top_k_indices]

    # Top-K中的正样本数
    num_hit = top_k_labels.sum()

    recall = num_hit / num_positive
    return recall


def compute_precision_at_k(predictions, labels, k=10):
    """
    计算Precision@K

    Args:
        predictions (np.ndarray): 预测分数
        labels (np.ndarray): 真实标签
        k (int): Top-K

    Returns:
        float: Precision@K分数
    """
    # 转换为numpy
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().detach().numpy()

    # Top-K预测
    top_k_indices = np.argsort(predictions)[::-1][:k]
    top_k_labels = labels[top_k_indices]

    # Top-K中的正样本数
    num_hit = top_k_labels.sum()

    precision = num_hit / k
    return precision


def compute_user_metrics(predictions, labels, user_ids, k_values=[10, 20]):
    """
    按用户计算指标（用于排序任务）

    Args:
        predictions (np.ndarray): 预测分数 [num_samples]
        labels (np.ndarray): 真实标签 [num_samples]
        user_ids (np.ndarray): 用户ID [num_samples]
        k_values (list): K值列表

    Returns:
        dict: 各项指标的平均值
    """
    # 转换为numpy
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().detach().numpy()
    if isinstance(user_ids, torch.Tensor):
        user_ids = user_ids.cpu().detach().numpy()

    unique_users = np.unique(user_ids)

    # 存储每个用户的指标
    user_metrics = {
        'auc': [],
    }
    for k in k_values:
        user_metrics[f'ndcg@{k}'] = []
        user_metrics[f'recall@{k}'] = []
        user_metrics[f'precision@{k}'] = []

    # 对每个用户计算指标
    for user_id in unique_users:
        user_mask = user_ids == user_id
        user_preds = predictions[user_mask]
        user_labels = labels[user_mask]

        # 跳过没有正样本的用户
        if user_labels.sum() == 0:
            continue

        # AUC
        if len(np.unique(user_labels)) > 1:
            user_metrics['auc'].append(compute_auc(user_preds, user_labels))

        # NDCG@K, Recall@K, Precision@K
        for k in k_values:
            user_metrics[f'ndcg@{k}'].append(
                compute_ndcg_at_k(user_preds, user_labels, k)
            )
            user_metrics[f'recall@{k}'].append(
                compute_recall_at_k(user_preds, user_labels, k)
            )
            user_metrics[f'precision@{k}'].append(
                compute_precision_at_k(user_preds, user_labels, k)
            )

    # 计算平均值
    avg_metrics = {}
    for metric_name, values in user_metrics.items():
        if len(values) > 0:
            avg_metrics[metric_name] = np.mean(values)
        else:
            avg_metrics[metric_name] = 0.0

    return avg_metrics


def compute_grouped_metrics(predictions, labels, user_ids, is_cold_start, k_values=[10, 20]):
    """
    分组计算指标（冷启动 vs 热启动）

    Args:
        predictions: 预测分数
        labels: 真实标签
        user_ids: 用户ID
        is_cold_start: 是否冷启动用户的标记 [num_samples]
        k_values: K值列表

    Returns:
        dict: {'cold_start': {...}, 'hot_start': {...}}
    """
    # 转换为numpy
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().detach().numpy()
    if isinstance(user_ids, torch.Tensor):
        user_ids = user_ids.cpu().detach().numpy()
    if isinstance(is_cold_start, torch.Tensor):
        is_cold_start = is_cold_start.cpu().detach().numpy()

    # 分组
    cold_mask = is_cold_start.astype(bool)
    hot_mask = ~cold_mask

    results = {}

    # 冷启动用户
    if cold_mask.sum() > 0:
        cold_metrics = compute_user_metrics(
            predictions[cold_mask],
            labels[cold_mask],
            user_ids[cold_mask],
            k_values
        )
        results['cold_start'] = cold_metrics
    else:
        results['cold_start'] = {metric: 0.0 for metric in ['auc'] + [f'{m}@{k}' for m in ['ndcg', 'recall', 'precision'] for k in k_values]}

    # 热启动用户
    if hot_mask.sum() > 0:
        hot_metrics = compute_user_metrics(
            predictions[hot_mask],
            labels[hot_mask],
            user_ids[hot_mask],
            k_values
        )
        results['hot_start'] = hot_metrics
    else:
        results['hot_start'] = {metric: 0.0 for metric in ['auc'] + [f'{m}@{k}' for m in ['ndcg', 'recall', 'precision'] for k in k_values]}

    return results


class MetricsTracker:
    """指标追踪器（用于训练过程中记录指标）"""

    def __init__(self):
        self.reset()

    def reset(self):
        """重置所有指标"""
        self.predictions = []
        self.labels = []
        self.user_ids = []
        self.is_cold_start = []

    def update(self, predictions, labels, user_ids, is_cold_start):
        """更新指标"""
        self.predictions.append(predictions.cpu().detach())
        self.labels.append(labels.cpu().detach())
        self.user_ids.append(user_ids.cpu().detach())
        self.is_cold_start.append(is_cold_start.cpu().detach())

    def compute(self, k_values=[10, 20]):
        """计算所有指标"""
        if len(self.predictions) == 0:
            return {}

        # 拼接所有batch
        predictions = torch.cat(self.predictions).numpy()
        labels = torch.cat(self.labels).numpy()
        user_ids = torch.cat(self.user_ids).numpy()
        is_cold_start = torch.cat(self.is_cold_start).numpy()

        # 计算分组指标
        metrics = compute_grouped_metrics(
            predictions, labels, user_ids, is_cold_start, k_values
        )

        return metrics

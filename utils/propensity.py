"""
Propensity Score计算工具

基于DR-VAE的公式：
θ_{u,i} = (Σ_u x_{u,i} / max_j{Σ_u x_{u,j}})^η
"""
import numpy as np
import torch


class PropensityScoreCalculator:
    """计算和管理propensity scores"""

    def __init__(self, eta=0.3, epsilon=1e-6):
        """
        Args:
            eta (float): 幂次参数，默认0.3
            epsilon (float): 数值稳定性小常数
        """
        self.eta = eta
        self.epsilon = epsilon
        self.propensity_scores = None

    def compute_propensity_scores(self, interaction_matrix):
        """计算propensity scores

        Args:
            interaction_matrix (np.ndarray or torch.Tensor):
                用户-物品交互矩阵，shape: [num_users, num_items]
                值为0或1（未交互/已交互）

        Returns:
            np.ndarray: propensity scores，shape: [num_users, num_items]
        """
        # 转换为numpy数组
        if isinstance(interaction_matrix, torch.Tensor):
            interaction_matrix = interaction_matrix.cpu().numpy()

        # 计算每个物品的总交互次数：Σ_u x_{u,i}
        item_popularity = np.sum(interaction_matrix, axis=0)  # shape: [num_items]

        # 计算最大流行度：max_j{Σ_u x_{u,j}}
        max_popularity = np.max(item_popularity) + self.epsilon

        # 计算归一化的流行度：Σ_u x_{u,i} / max_j{Σ_u x_{u,j}}
        normalized_popularity = item_popularity / max_popularity

        # 应用幂次变换：(...)^η
        propensity_scores = np.power(normalized_popularity + self.epsilon, self.eta)

        # 广播到所有用户：shape [num_users, num_items]
        num_users = interaction_matrix.shape[0]
        propensity_scores = np.tile(propensity_scores, (num_users, 1))

        self.propensity_scores = propensity_scores
        return propensity_scores

    def get_propensity_for_batch(self, user_ids, item_ids):
        """获取batch中的propensity scores

        Args:
            user_ids (list or np.ndarray): 用户ID列表
            item_ids (list or np.ndarray): 物品ID列表

        Returns:
            np.ndarray: 对应的propensity scores
        """
        if self.propensity_scores is None:
            raise ValueError("Propensity scores not computed yet. "
                             "Call compute_propensity_scores first.")

        user_ids = np.array(user_ids)
        item_ids = np.array(item_ids)

        return self.propensity_scores[user_ids, item_ids]

    def to_tensor(self, device='cpu'):
        """将propensity scores转换为PyTorch tensor

        Args:
            device (str): 设备（'cpu' 或 'cuda'）

        Returns:
            torch.Tensor: propensity scores tensor
        """
        if self.propensity_scores is None:
            raise ValueError("Propensity scores not computed yet.")

        return torch.tensor(self.propensity_scores, dtype=torch.float32).to(device)


def compute_inverse_propensity_weights(propensity_scores, epsilon=1e-6):
    """计算逆倾向加权（IPS weights）

    Args:
        propensity_scores (np.ndarray or torch.Tensor): propensity scores
        epsilon (float): 数值稳定性小常数

    Returns:
        相同类型的逆倾向权重
    """
    if isinstance(propensity_scores, torch.Tensor):
        return 1.0 / (propensity_scores + epsilon)
    else:
        return 1.0 / (propensity_scores + epsilon)


def clip_propensity_scores(propensity_scores, min_val=0.01, max_val=1.0):
    """裁剪propensity scores到合理范围

    Args:
        propensity_scores: propensity scores
        min_val (float): 最小值
        max_val (float): 最大值

    Returns:
        裁剪后的propensity scores
    """
    if isinstance(propensity_scores, torch.Tensor):
        return torch.clamp(propensity_scores, min_val, max_val)
    else:
        return np.clip(propensity_scores, min_val, max_val)

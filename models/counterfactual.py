"""
反事实生成模块

借鉴CauseRec的思想，在隐空间进行反事实行为生成：
1. 识别indispensable和dispensable概念
2. 在隐空间进行反事实变换
3. 维护concept memory queue
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque


class CounterfactualConceptIdentifier(nn.Module):
    """
    反事实概念识别器

    在隐空间识别indispensable和dispensable概念
    """

    def __init__(self, hidden_dim, concept_replace_ratio=0.5):
        """
        Args:
            hidden_dim (int): 隐层维度
            concept_replace_ratio (float): 概念替换比例
        """
        super(CounterfactualConceptIdentifier, self).__init__()
        self.hidden_dim = hidden_dim
        self.concept_replace_ratio = concept_replace_ratio

        # 概念重要性评分网络
        self.importance_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def identify_concepts(self, hidden_features, target_item_embedding):
        """
        识别indispensable和dispensable概念

        Args:
            hidden_features (torch.Tensor): 隐层特征 p_s 或 q_s
                shape: [batch_size, hidden_dim]
            target_item_embedding (torch.Tensor): 目标物品的嵌入
                shape: [batch_size, embedding_dim] 或 [batch_size, hidden_dim]

        Returns:
            tuple: (indispensable_mask, dispensable_mask)
                每个mask的shape: [batch_size, hidden_dim]
        """
        batch_size = hidden_features.size(0)

        # 确保target_item_embedding维度匹配
        if target_item_embedding.size(1) != self.hidden_dim:
            # 使用简单的线性投影
            target_proj = F.linear(
                target_item_embedding,
                torch.randn(self.hidden_dim, target_item_embedding.size(1)).to(
                    target_item_embedding.device
                )
            )
        else:
            target_proj = target_item_embedding

        # 拼接隐层特征和目标物品嵌入
        combined = torch.cat([hidden_features, target_proj], dim=1)

        # 计算每个维度的重要性分数
        importance_scores = self.importance_scorer(combined)  # [batch_size, hidden_dim]

        # 根据重要性分数排序
        # Top concept_replace_ratio 为 indispensable
        # Bottom concept_replace_ratio 为 dispensable
        threshold_idx = int(self.hidden_dim * self.concept_replace_ratio)

        # 对每个样本独立排序
        sorted_scores, sorted_indices = torch.sort(importance_scores, dim=1, descending=True)

        # 创建mask
        indispensable_mask = torch.zeros_like(importance_scores, dtype=torch.bool)
        dispensable_mask = torch.zeros_like(importance_scores, dtype=torch.bool)

        for i in range(batch_size):
            # Indispensable: top-k 最重要的
            indisp_indices = sorted_indices[i, :threshold_idx]
            indispensable_mask[i, indisp_indices] = True

            # Dispensable: bottom-k 最不重要的
            disp_indices = sorted_indices[i, -threshold_idx:]
            dispensable_mask[i, disp_indices] = True

        return indispensable_mask, dispensable_mask

    def identify_dispensable_only(self, hidden_features, target_item_embedding):
        """
        仅识别dispensable概念（用于去噪）

        Args:
            hidden_features: 隐层特征
            target_item_embedding: 目标物品嵌入

        Returns:
            torch.Tensor: dispensable_mask
        """
        _, dispensable_mask = self.identify_concepts(
            hidden_features, target_item_embedding
        )
        return dispensable_mask


class CounterfactualTransformer(nn.Module):
    """
    反事实变换器

    在隐空间进行反事实变换，使用memory queue存储历史概念
    """

    def __init__(self, hidden_dim, memory_queue_size=1024):
        """
        Args:
            hidden_dim (int): 隐层维度
            memory_queue_size (int): memory queue大小
        """
        super(CounterfactualTransformer, self).__init__()
        self.hidden_dim = hidden_dim
        self.memory_queue_size = memory_queue_size

        # FIFO队列存储历史概念
        self.concept_memory_queue = deque(maxlen=memory_queue_size)

    def generate_counterfactual(self, hidden_features, concept_mask):
        """
        生成反事实特征

        Args:
            hidden_features (torch.Tensor): 原始隐层特征
                shape: [batch_size, hidden_dim]
            concept_mask (torch.Tensor): 要替换的概念mask
                shape: [batch_size, hidden_dim]

        Returns:
            torch.Tensor: 反事实隐层特征，shape同hidden_features
        """
        batch_size = hidden_features.size(0)
        device = hidden_features.device

        # 复制原始特征
        counterfactual_features = hidden_features.clone()

        # 如果memory queue为空，用随机噪声初始化
        if len(self.concept_memory_queue) == 0:
            replacement_values = torch.randn_like(hidden_features)
        else:
            # 从memory queue随机采样
            queue_size = len(self.concept_memory_queue)
            sampled_indices = torch.randint(0, queue_size, (batch_size,))

            replacement_values = torch.zeros_like(hidden_features)
            for i, idx in enumerate(sampled_indices):
                replacement_values[i] = self.concept_memory_queue[idx]

            replacement_values = replacement_values.to(device)

        # 根据mask替换对应维度
        counterfactual_features = torch.where(
            concept_mask,
            replacement_values,
            hidden_features
        )

        return counterfactual_features

    def update_memory_queue(self, hidden_features):
        """
        更新concept memory queue

        Args:
            hidden_features (torch.Tensor): 当前batch的隐层特征
                shape: [batch_size, hidden_dim]
        """
        # 将batch中的每个样本加入队列
        for i in range(hidden_features.size(0)):
            self.concept_memory_queue.append(
                hidden_features[i].detach().cpu()
            )

    def clear_memory_queue(self):
        """清空memory queue"""
        self.concept_memory_queue.clear()


class CounterfactualGenerator(nn.Module):
    """
    反事实生成器（整合identifier和transformer）
    """

    def __init__(self, hidden_dim, concept_replace_ratio=0.5, memory_queue_size=1024):
        """
        Args:
            hidden_dim (int): 隐层维度
            concept_replace_ratio (float): 概念替换比例
            memory_queue_size (int): memory queue大小
        """
        super(CounterfactualGenerator, self).__init__()

        self.identifier = CounterfactualConceptIdentifier(
            hidden_dim, concept_replace_ratio
        )
        self.transformer = CounterfactualTransformer(
            hidden_dim, memory_queue_size
        )

    def forward(self, hidden_features, target_item_embedding, mode='denoise'):
        """
        生成反事实特征

        Args:
            hidden_features (torch.Tensor): 隐层特征
            target_item_embedding (torch.Tensor): 目标物品嵌入
            mode (str): 'denoise' 或 'destructive'
                - 'denoise': 替换dispensable概念（去噪，正样本）
                - 'destructive': 替换indispensable概念（破坏，负样本）

        Returns:
            torch.Tensor: 反事实隐层特征
        """
        # 识别概念
        indispensable_mask, dispensable_mask = self.identifier.identify_concepts(
            hidden_features, target_item_embedding
        )

        # 根据模式选择mask
        if mode == 'denoise':
            concept_mask = dispensable_mask
        elif mode == 'destructive':
            concept_mask = indispensable_mask
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # 生成反事实特征
        counterfactual_features = self.transformer.generate_counterfactual(
            hidden_features, concept_mask
        )

        return counterfactual_features

    def update_memory(self, hidden_features):
        """更新memory queue"""
        self.transformer.update_memory_queue(hidden_features)

    def clear_memory(self):
        """清空memory queue"""
        self.transformer.clear_memory_queue()


class DenoisingModule(nn.Module):
    """
    去噪模块（用于热启动用户）

    对热启动用户的行为进行去噪，生成更高质量的行为表示
    """

    def __init__(self, hidden_dim, concept_replace_ratio=0.5):
        """
        Args:
            hidden_dim (int): 隐层维度
            concept_replace_ratio (float): 去噪比例
        """
        super(DenoisingModule, self).__init__()
        self.hidden_dim = hidden_dim

        # 概念识别器（仅识别噪声）
        self.noise_identifier = CounterfactualConceptIdentifier(
            hidden_dim, concept_replace_ratio
        )

    def denoise(self, attr_hidden, behavior_hidden, target_item_embedding):
        """
        去噪行为表示

        核心思想：用属性编码p_s中的高质量概念替换行为编码q_s中的噪声概念

        Args:
            attr_hidden (torch.Tensor): 属性编码 p_s
            behavior_hidden (torch.Tensor): 行为编码 q_s（带噪声）
            target_item_embedding (torch.Tensor): 目标物品嵌入

        Returns:
            torch.Tensor: 去噪后的行为编码 q_s'
        """
        # 识别行为编码中的噪声概念（dispensable）
        _, noise_mask = self.noise_identifier.identify_concepts(
            behavior_hidden, target_item_embedding
        )

        # 用属性编码中对应维度的值替换噪声
        denoised_behavior = torch.where(
            noise_mask,
            attr_hidden,  # 用p_s替换
            behavior_hidden  # 保持q_s
        )

        return denoised_behavior

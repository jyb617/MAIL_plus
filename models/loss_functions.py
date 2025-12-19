"""
损失函数模块

包含：
1. 无偏重构损失（基于DR-VAE的Poisson分布）
2. MMD损失（最大均值差异）
3. 反事实对比损失（核心创新）
4. Zero-Shot Tower总损失
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnbiasedReconstructionLoss(nn.Module):
    """
    无偏重构损失

    使用propensity score进行无偏估计，基于Poisson分布
    """

    def __init__(self, epsilon=1e-6):
        """
        Args:
            epsilon (float): 数值稳定性小常数
        """
        super(UnbiasedReconstructionLoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, reconstructed, target, propensity_scores, mask=None):
        """
        计算无偏重构损失

        对于Poisson分布（参考DR-VAE）：
        L = Σ [v̂ - (x/θ) * log(v̂)]

        Args:
            reconstructed (torch.Tensor): 重构值 v̂
            target (torch.Tensor): 真实值 x（0或1）
            propensity_scores (torch.Tensor): 倾向性分数 θ
            mask (torch.Tensor, optional): 掩码（仅计算mask=1的位置）

        Returns:
            torch.Tensor: 损失值（标量）
        """
        # 确保数值稳定性
        reconstructed = torch.clamp(reconstructed, min=self.epsilon)
        propensity_scores = torch.clamp(propensity_scores, min=self.epsilon)

        # 计算无偏Poisson损失
        # L = v̂ - (x/θ) * log(v̂)
        weighted_target = target / propensity_scores
        loss = reconstructed - weighted_target * torch.log(reconstructed)

        # 应用mask（如果提供）
        if mask is not None:
            loss = loss * mask

        # 平均损失
        if mask is not None:
            loss = loss.sum() / (mask.sum() + self.epsilon)
        else:
            loss = loss.mean()

        return loss


class MMDLoss(nn.Module):
    """
    最大均值差异（Maximum Mean Discrepancy）损失

    用于对齐p_s和q_s的分布
    """

    def __init__(self, kernel='rbf'):
        """
        Args:
            kernel (str): 核函数类型，'rbf' or 'linear'
        """
        super(MMDLoss, self).__init__()
        self.kernel = kernel

    def compute_kernel(self, x, y):
        """
        计算核矩阵

        Args:
            x (torch.Tensor): [batch_size, feature_dim]
            y (torch.Tensor): [batch_size, feature_dim]

        Returns:
            torch.Tensor: 核矩阵
        """
        if self.kernel == 'rbf':
            # RBF kernel: K(x,y) = exp(-||x-y||^2 / (2*sigma^2))
            x_norm = (x ** 2).sum(1).view(-1, 1)
            y_norm = (y ** 2).sum(1).view(1, -1)
            dist = x_norm + y_norm - 2.0 * torch.mm(x, y.t())

            # 使用中位数启发式设置sigma
            sigma = torch.median(dist)
            sigma = torch.clamp(sigma, min=1e-6)

            return torch.exp(-dist / (2 * sigma))

        elif self.kernel == 'linear':
            # Linear kernel: K(x,y) = x^T y
            return torch.mm(x, y.t())

        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")

    def forward(self, x, y):
        """
        计算MMD损失

        MMD^2 = ||1/n Σφ(x) - 1/m Σφ(y)||^2
              = 1/n^2 ΣΣK(x_i,x_j) + 1/m^2 ΣΣK(y_i,y_j) - 2/(nm) ΣΣK(x_i,y_j)

        Args:
            x (torch.Tensor): 第一个分布的样本 [batch_size, feature_dim]
            y (torch.Tensor): 第二个分布的样本 [batch_size, feature_dim]

        Returns:
            torch.Tensor: MMD损失
        """
        n = x.size(0)
        m = y.size(0)

        # 计算核矩阵
        K_xx = self.compute_kernel(x, x)
        K_yy = self.compute_kernel(y, y)
        K_xy = self.compute_kernel(x, y)

        # 计算MMD^2
        mmd = K_xx.sum() / (n * n) + K_yy.sum() / (m * m) - 2 * K_xy.sum() / (n * m)

        return mmd


class ContrastiveLoss(nn.Module):
    """
    反事实对比损失（核心创新）

    使用InfoNCE风格的对比损失
    """

    def __init__(self, temperature=0.1):
        """
        Args:
            temperature (float): 温度超参数τ
        """
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, anchor, positive, negative):
        """
        计算对比损失

        L = -log(exp(sim(anchor, positive)/τ) /
                 (exp(sim(anchor, positive)/τ) + exp(sim(anchor, negative)/τ)))

        Args:
            anchor (torch.Tensor): 锚点（原始behavior）
            positive (torch.Tensor): 正样本（去噪behavior）
            negative (torch.Tensor): 负样本（破坏性behavior）

        Returns:
            torch.Tensor: 对比损失
        """
        # 计算余弦相似度
        sim_positive = F.cosine_similarity(anchor, positive, dim=1)
        sim_negative = F.cosine_similarity(anchor, negative, dim=1)

        # 应用温度缩放
        sim_positive = sim_positive / self.temperature
        sim_negative = sim_negative / self.temperature

        # 使用log-sum-exp技巧提高数值稳定性
        # log(exp(a) / (exp(a) + exp(b))) = a - log(exp(a) + exp(b))
        #                                  = a - log_sum_exp([a, b])
        logits = torch.stack([sim_positive, sim_negative], dim=1)
        log_sum_exp = torch.logsumexp(logits, dim=1)

        loss = -sim_positive + log_sum_exp

        return loss.mean()


class ContrastiveLossMultiNegative(nn.Module):
    """
    多负样本的对比损失

    支持多个负样本
    """

    def __init__(self, temperature=0.1):
        super(ContrastiveLossMultiNegative, self).__init__()
        self.temperature = temperature

    def forward(self, anchor, positive, negatives):
        """
        Args:
            anchor (torch.Tensor): [batch_size, feature_dim]
            positive (torch.Tensor): [batch_size, feature_dim]
            negatives (torch.Tensor): [batch_size, num_negatives, feature_dim]

        Returns:
            torch.Tensor: 对比损失
        """
        batch_size = anchor.size(0)

        # 计算正样本相似度
        sim_positive = F.cosine_similarity(
            anchor.unsqueeze(1), positive.unsqueeze(1), dim=2
        ).squeeze(1)  # [batch_size]

        # 计算负样本相似度
        anchor_expanded = anchor.unsqueeze(1).expand_as(negatives)
        sim_negatives = F.cosine_similarity(
            anchor_expanded, negatives, dim=2
        )  # [batch_size, num_negatives]

        # 应用温度缩放
        sim_positive = sim_positive / self.temperature
        sim_negatives = sim_negatives / self.temperature

        # InfoNCE loss
        # log(exp(pos) / (exp(pos) + Σexp(neg)))
        logits = torch.cat([sim_positive.unsqueeze(1), sim_negatives], dim=1)
        log_sum_exp = torch.logsumexp(logits, dim=1)

        loss = -sim_positive + log_sum_exp

        return loss.mean()


def zero_shot_tower_loss(zero_shot_tower, batch, propensity_scores, config):
    """
    Zero-Shot Tower总损失

    L_zst = L_unbiased_recon + L_unbiased_cross + L_mmd + L_contrastive

    Args:
        zero_shot_tower (ZeroShotTower): Zero-Shot Tower模型
        batch (dict): batch数据
        propensity_scores (torch.Tensor): propensity scores
        config (dict): 配置字典

    Returns:
        dict: 包含各项损失的字典
    """
    device = config['device']
    lambda_mmd = config['lambda_mmd']
    lambda_contrast = config['lambda_contrast']

    # 初始化损失函数
    unbiased_loss_fn = UnbiasedReconstructionLoss(epsilon=config['epsilon'])
    mmd_loss_fn = MMDLoss(kernel='rbf')
    contrastive_loss_fn = ContrastiveLoss(temperature=config['temperature'])

    # 前向传播
    results = zero_shot_tower(batch, mode='both')

    # 准备真实行为向量（用于重构）
    # 将batch['behavior']转换为one-hot或multi-hot向量
    batch_size = batch['user_idx'].size(0)
    num_items = zero_shot_tower.dual_autoencoder.num_items

    # 创建真实行为的multi-hot向量
    true_behavior = torch.zeros(batch_size, num_items).to(device)
    for i in range(batch_size):
        behavior_items = batch['behavior'][i]
        # 过滤掉padding（假设0是padding）
        valid_items = behavior_items[behavior_items > 0]
        if len(valid_items) > 0:
            true_behavior[i, valid_items] = 1

    # ========== 1. 无偏自重构损失 ==========
    # L1: 属性自重构（这里简化为MSE，因为属性不是交互）
    L_attr_recon = F.mse_loss(
        results['attr_recon'],
        results['attrs_original']
    )

    # L2: 行为自重构（无偏Poisson）
    L_behavior_recon = unbiased_loss_fn(
        results['behavior_recon'],
        true_behavior,
        propensity_scores
    )

    # ========== 2. 无偏交叉重构损失 ==========
    # L3: 用属性编码重构行为
    L_behavior_from_attr = unbiased_loss_fn(
        results['behavior_from_attr'],
        true_behavior,
        propensity_scores
    )

    # L4: 用行为编码重构属性
    L_attr_from_behavior = F.mse_loss(
        results['attr_from_behavior'],
        results['attrs_original']
    )

    # ========== 3. MMD损失 ==========
    p_s = results['p_s']
    q_s = results['q_s']
    L_mmd = mmd_loss_fn(p_s, q_s)

    # ========== 4. 反事实对比损失 ==========
    # 获取目标物品的嵌入
    target_items = batch['item_idx']
    target_item_embedding = zero_shot_tower.dual_autoencoder.item_embedding(target_items)

    # 生成反事实正负样本
    positive_behavior, negative_behavior = zero_shot_tower.generate_counterfactual_pairs(
        batch, target_item_embedding
    )

    # 原始行为（从属性生成）
    anchor_behavior = results['behavior_from_attr']

    # 计算对比损失
    L_contrastive = contrastive_loss_fn(
        anchor_behavior,
        positive_behavior,
        negative_behavior
    )

    # ========== 总损失 ==========
    total_loss = (
        L_attr_recon +
        L_behavior_recon +
        L_behavior_from_attr +
        L_attr_from_behavior +
        lambda_mmd * L_mmd +
        lambda_contrast * L_contrastive
    )

    # 返回各项损失（用于日志）
    losses = {
        'total': total_loss,
        'attr_recon': L_attr_recon,
        'behavior_recon': L_behavior_recon,
        'behavior_from_attr': L_behavior_from_attr,
        'attr_from_behavior': L_attr_from_behavior,
        'mmd': L_mmd,
        'contrastive': L_contrastive,
    }

    return losses


def ranking_tower_loss(predictions, labels):
    """
    Ranking Tower损失（标准二分类交叉熵）

    Args:
        predictions (torch.Tensor): 预测值 [batch_size]
        labels (torch.Tensor): 真实标签 [batch_size]

    Returns:
        torch.Tensor: 损失值
    """
    return F.binary_cross_entropy(predictions, labels.float())

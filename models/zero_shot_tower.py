"""
Zero-Shot Tower模块

包含：
1. 双自编码器结构（Attribute AutoEncoder + Behavior AutoEncoder）
2. 注意力层
3. 反事实生成集成
4. 去噪功能
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .counterfactual import CounterfactualGenerator, DenoisingModule


class ResidualBlock(nn.Module):
    """残差块（参考MAIL Figure 3）"""

    def __init__(self, input_dim, output_dim, dropout=0.5):
        super(ResidualBlock, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.bn = nn.BatchNorm1d(output_dim)
        self.dropout = nn.Dropout(dropout)

        # Shortcut connection
        self.shortcut = nn.Linear(input_dim, output_dim) if input_dim != output_dim else None

    def forward(self, x):
        identity = x

        out = self.fc(x)
        out = self.bn(out)
        out = F.relu(out)
        out = self.dropout(out)

        # Shortcut
        if self.shortcut is not None:
            identity = self.shortcut(identity)

        out = out + identity
        return out


class AttentionLayer(nn.Module):
    """注意力层，用于特征加权"""

    def __init__(self, input_dim, num_heads=4):
        super(AttentionLayer, self).__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(input_dim, num_heads, batch_first=True)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入特征
                如果是2D: [batch_size, feature_dim]
                如果是3D: [batch_size, seq_len, feature_dim]

        Returns:
            torch.Tensor: 加权后的特征
        """
        # 如果是2D，添加序列维度
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [batch_size, 1, feature_dim]

        # Self-attention
        attn_output, _ = self.attention(x, x, x)

        # 如果原本是2D，去掉序列维度
        if attn_output.size(1) == 1:
            attn_output = attn_output.squeeze(1)

        return attn_output


class AutoEncoder(nn.Module):
    """自编码器（带残差连接）"""

    def __init__(self, input_dim, encoder_dims, hidden_dim, decoder_dims, output_dim, dropout=0.5):
        """
        Args:
            input_dim (int): 输入维度
            encoder_dims (list): Encoder的MLP层维度
            hidden_dim (int): 隐层维度
            decoder_dims (list): Decoder的MLP层维度
            output_dim (int): 输出维度
            dropout (float): Dropout率
        """
        super(AutoEncoder, self).__init__()

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for dim in encoder_dims:
            encoder_layers.append(ResidualBlock(prev_dim, dim, dropout))
            prev_dim = dim
        # 最后一层到hidden_dim
        encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        prev_dim = hidden_dim
        for dim in decoder_dims:
            decoder_layers.append(ResidualBlock(prev_dim, dim, dropout))
            prev_dim = dim
        # 最后一层到output_dim
        decoder_layers.append(nn.Linear(prev_dim, output_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        """编码"""
        return self.encoder(x)

    def decode(self, z):
        """解码"""
        return self.decoder(z)

    def forward(self, x):
        """前向传播"""
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z


class DualAutoEncoder(nn.Module):
    """
    双自编码器结构

    包含两个自编码器：
    1. Attribute AutoEncoder: h_a -> p_s -> (â, v̂)
    2. Behavior AutoEncoder: h_v -> q_s -> (â, v̂)
    """

    def __init__(self, config, num_users, num_items, num_genres):
        """
        Args:
            config (dict): 配置字典
            num_users (int): 用户数
            num_items (int): 物品数
            num_genres (int): 类别数
        """
        super(DualAutoEncoder, self).__init__()

        self.embedding_dim = config['embedding_dim']
        self.hidden_dim = config['hidden_dim']
        self.encoder_dims = config['encoder_dims']
        self.decoder_dims = config['decoder_dims']
        self.dropout = config['dropout']
        self.num_items = num_items

        # Embedding layers
        self.user_embedding = nn.Embedding(num_users, self.embedding_dim)
        self.item_embedding = nn.Embedding(num_items, self.embedding_dim)

        # 属性输入维度：user_embedding + age + gender + occupation
        self.attr_input_dim = self.embedding_dim + 3

        # 行为输入维度：item_sequence_embedding
        self.behavior_input_dim = self.embedding_dim * 50  # 假设序列长度为50

        # 属性输出维度（重构用）
        self.attr_output_dim = self.attr_input_dim

        # 行为输出维度（重构用）：物品数量（用于预测交互）
        self.behavior_output_dim = num_items

        # 注意力层
        self.attr_attention = AttentionLayer(self.attr_input_dim)
        self.behavior_attention = AttentionLayer(self.embedding_dim)

        # Attribute AutoEncoder
        self.attr_autoencoder = AutoEncoder(
            input_dim=self.attr_input_dim,
            encoder_dims=self.encoder_dims,
            hidden_dim=self.hidden_dim,
            decoder_dims=self.decoder_dims,
            output_dim=self.attr_output_dim,
            dropout=self.dropout
        )

        # Behavior AutoEncoder
        self.behavior_autoencoder = AutoEncoder(
            input_dim=self.behavior_input_dim,
            encoder_dims=self.encoder_dims,
            hidden_dim=self.hidden_dim,
            decoder_dims=self.decoder_dims,
            output_dim=self.behavior_output_dim,
            dropout=self.dropout
        )

        # 交叉解码器（用于交叉重构）
        # D1: hidden -> attributes
        self.cross_decoder_attr = nn.Sequential(
            *[ResidualBlock(self.hidden_dim, dim, self.dropout)
              for dim in self.decoder_dims],
            nn.Linear(self.decoder_dims[-1], self.attr_output_dim)
        )

        # D2: hidden -> behavior
        self.cross_decoder_behavior = nn.Sequential(
            *[ResidualBlock(self.hidden_dim, dim, self.dropout)
              for dim in self.decoder_dims],
            nn.Linear(self.decoder_dims[-1], self.behavior_output_dim)
        )

    def prepare_attributes(self, batch):
        """准备属性特征

        Args:
            batch (dict): batch数据

        Returns:
            torch.Tensor: 属性特征 [batch_size, attr_input_dim]
        """
        user_idx = batch['user_idx']
        age = batch['age'].unsqueeze(1)
        gender = batch['gender'].unsqueeze(1).float()
        occupation = batch['occupation'].unsqueeze(1).float()

        # User embedding
        user_emb = self.user_embedding(user_idx)

        # 拼接所有属性
        attrs = torch.cat([user_emb, age, gender, occupation], dim=1)

        return attrs

    def prepare_behavior(self, batch):
        """准备行为特征

        Args:
            batch (dict): batch数据

        Returns:
            torch.Tensor: 行为特征 [batch_size, behavior_input_dim]
        """
        behavior_seq = batch['behavior']  # [batch_size, seq_len]

        # Item embeddings
        behavior_emb = self.item_embedding(behavior_seq)  # [batch_size, seq_len, embedding_dim]

        # 注意力加权
        behavior_weighted = self.behavior_attention(behavior_emb)  # [batch_size, seq_len, embedding_dim]

        # Flatten
        behavior_flat = behavior_weighted.flatten(1)  # [batch_size, seq_len * embedding_dim]

        return behavior_flat

    def forward(self, batch, mode='both'):
        """
        前向传播

        Args:
            batch (dict): batch数据
            mode (str): 'attr', 'behavior', or 'both'

        Returns:
            dict: 包含各种编码和重构结果
        """
        results = {}

        # 准备属性特征
        attrs = self.prepare_attributes(batch)
        h_a = self.attr_attention(attrs)

        # Attribute AutoEncoder
        p_s = self.attr_autoencoder.encode(h_a)
        attr_recon = self.attr_autoencoder.decode(p_s)

        results['p_s'] = p_s
        results['attr_recon'] = attr_recon
        results['attrs_original'] = attrs

        # 如果有行为数据（热启动用户）
        if mode in ['behavior', 'both']:
            behavior = self.prepare_behavior(batch)
            h_v = behavior

            # Behavior AutoEncoder
            q_s = self.behavior_autoencoder.encode(h_v)
            behavior_recon = self.behavior_autoencoder.decode(q_s)

            results['q_s'] = q_s
            results['behavior_recon'] = behavior_recon

        # 交叉重构
        # 用p_s重构behavior
        behavior_from_attr = self.cross_decoder_behavior(p_s)
        results['behavior_from_attr'] = behavior_from_attr

        if mode in ['behavior', 'both']:
            # 用q_s重构attribute
            attr_from_behavior = self.cross_decoder_attr(q_s)
            results['attr_from_behavior'] = attr_from_behavior

        return results


class ZeroShotTower(nn.Module):
    """
    Zero-Shot Tower完整模块

    整合了双自编码器、反事实生成、去噪等功能
    """

    def __init__(self, config, num_users, num_items, num_genres):
        super(ZeroShotTower, self).__init__()

        self.config = config
        self.hidden_dim = config['hidden_dim']

        # 双自编码器
        self.dual_autoencoder = DualAutoEncoder(config, num_users, num_items, num_genres)

        # 反事实生成器
        self.counterfactual_generator = CounterfactualGenerator(
            hidden_dim=self.hidden_dim,
            concept_replace_ratio=config['concept_replace_ratio'],
            memory_queue_size=config['memory_queue_size']
        )

        # 去噪模块
        self.denoising_module = DenoisingModule(
            hidden_dim=self.hidden_dim,
            concept_replace_ratio=config['concept_replace_ratio']
        )

    def forward(self, batch, mode='both'):
        """前向传播"""
        return self.dual_autoencoder(batch, mode)

    def generate_virtual_behavior(self, batch):
        """
        为冷启动用户生成虚拟行为

        Args:
            batch (dict): batch数据

        Returns:
            torch.Tensor: 虚拟行为向量 [batch_size, num_items]
        """
        # 仅使用属性
        results = self.dual_autoencoder(batch, mode='attr')

        # 从属性生成行为
        virtual_behavior = results['behavior_from_attr']

        return virtual_behavior

    def denoise_behavior(self, batch, target_item_embedding):
        """
        为热启动用户去噪行为

        Args:
            batch (dict): batch数据
            target_item_embedding (torch.Tensor): 目标物品嵌入

        Returns:
            torch.Tensor: 去噪后的行为向量
        """
        # 获取p_s和q_s
        results = self.dual_autoencoder(batch, mode='both')
        p_s = results['p_s']
        q_s = results['q_s']

        # 去噪
        q_s_denoised = self.denoising_module.denoise(p_s, q_s, target_item_embedding)

        # 解码
        denoised_behavior = self.dual_autoencoder.cross_decoder_behavior(q_s_denoised)

        return denoised_behavior

    def generate_counterfactual_pairs(self, batch, target_item_embedding):
        """
        生成反事实正负样本对

        Args:
            batch (dict): batch数据
            target_item_embedding (torch.Tensor): 目标物品嵌入

        Returns:
            tuple: (positive_behavior, negative_behavior)
        """
        # 获取p_s
        results = self.dual_autoencoder(batch, mode='attr')
        p_s = results['p_s']

        # 生成正样本（去噪）
        p_s_positive = self.counterfactual_generator(
            p_s, target_item_embedding, mode='denoise'
        )
        positive_behavior = self.dual_autoencoder.cross_decoder_behavior(p_s_positive)

        # 生成负样本（破坏）
        p_s_negative = self.counterfactual_generator(
            p_s, target_item_embedding, mode='destructive'
        )
        negative_behavior = self.dual_autoencoder.cross_decoder_behavior(p_s_negative)

        return positive_behavior, negative_behavior

    def update_memory_queue(self, batch):
        """更新反事实概念的memory queue"""
        results = self.dual_autoencoder(batch, mode='attr')
        p_s = results['p_s']
        self.counterfactual_generator.update_memory(p_s)

    def clear_memory_queue(self):
        """清空memory queue"""
        self.counterfactual_generator.clear_memory()

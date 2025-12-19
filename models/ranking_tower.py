"""
Ranking Tower模块

保持MAIL的model-agnostic设计，可以是简单的MLP或复杂的DMR
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RankingTower(nn.Module):
    """
    Ranking Tower

    输入：用户属性 + 用户行为 + 目标物品特征
    输出：CTR预测（0-1之间）
    """

    def __init__(self, config, num_users, num_items, num_genres):
        """
        Args:
            config (dict): 配置字典
            num_users (int): 用户数
            num_items (int): 物品数
            num_genres (int): 类别数
        """
        super(RankingTower, self).__init__()

        self.embedding_dim = config['embedding_dim']
        self.ranking_dims = config['ranking_dims']
        self.dropout = config['dropout']
        self.num_items = num_items

        # Embedding layers
        self.user_embedding = nn.Embedding(num_users, self.embedding_dim)
        self.item_embedding = nn.Embedding(num_items, self.embedding_dim)

        # 输入维度计算：
        # - user_embedding: embedding_dim
        # - age: 1
        # - gender: 1
        # - occupation: 1
        # - behavior_vector: num_items（从zero-shot tower生成或去噪）
        # - target_item_embedding: embedding_dim
        # - target_item_genres: num_genres
        self.input_dim = (
            self.embedding_dim +  # user embedding
            3 +                   # age, gender, occupation
            num_items +           # behavior vector
            self.embedding_dim +  # target item embedding
            num_genres            # target item genres
        )

        # MLP layers
        mlp_layers = []
        prev_dim = self.input_dim
        for dim in self.ranking_dims:
            mlp_layers.append(nn.Linear(prev_dim, dim))
            mlp_layers.append(nn.BatchNorm1d(dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(self.dropout))
            prev_dim = dim

        # 输出层
        mlp_layers.append(nn.Linear(prev_dim, 1))
        mlp_layers.append(nn.Sigmoid())

        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, user_attrs, user_behavior, target_item_idx, target_item_genres):
        """
        前向传播

        Args:
            user_attrs (dict): 用户属性
                - user_idx: [batch_size]
                - age: [batch_size]
                - gender: [batch_size]
                - occupation: [batch_size]
            user_behavior (torch.Tensor): 用户行为向量 [batch_size, num_items]
                （已经从zero-shot tower生成或去噪）
            target_item_idx (torch.Tensor): 目标物品索引 [batch_size]
            target_item_genres (torch.Tensor): 目标物品类别 [batch_size, num_genres]

        Returns:
            torch.Tensor: CTR预测 [batch_size]
        """
        # 用户嵌入
        user_emb = self.user_embedding(user_attrs['user_idx'])

        # 用户属性
        age = user_attrs['age'].unsqueeze(1)
        gender = user_attrs['gender'].unsqueeze(1).float()
        occupation = user_attrs['occupation'].unsqueeze(1).float()

        # 目标物品嵌入
        target_item_emb = self.item_embedding(target_item_idx)

        # 拼接所有特征
        features = torch.cat([
            user_emb,           # [batch_size, embedding_dim]
            age,                # [batch_size, 1]
            gender,             # [batch_size, 1]
            occupation,         # [batch_size, 1]
            user_behavior,      # [batch_size, num_items]
            target_item_emb,    # [batch_size, embedding_dim]
            target_item_genres, # [batch_size, num_genres]
        ], dim=1)

        # MLP
        output = self.mlp(features).squeeze(1)

        return output


class SimpleDNN(nn.Module):
    """
    简化版的DNN Ranking Tower（备用）
    """

    def __init__(self, input_dim, hidden_dims, dropout=0.5):
        super(SimpleDNN, self).__init__()

        layers = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).squeeze(1)


class DeepCrossNetwork(nn.Module):
    """
    Deep & Cross Network (DCN) 版本的Ranking Tower（高级版本）

    结合了显式的特征交叉（Cross Network）和隐式的特征学习（Deep Network）
    """

    def __init__(self, input_dim, cross_layers=3, deep_dims=[512, 256, 128], dropout=0.5):
        super(DeepCrossNetwork, self).__init__()

        # Cross Network
        self.cross_layers = nn.ModuleList([
            nn.Linear(input_dim, input_dim) for _ in range(cross_layers)
        ])

        # Deep Network
        deep_network = []
        prev_dim = input_dim
        for dim in deep_dims:
            deep_network.append(nn.Linear(prev_dim, dim))
            deep_network.append(nn.BatchNorm1d(dim))
            deep_network.append(nn.ReLU())
            deep_network.append(nn.Dropout(dropout))
            prev_dim = dim

        self.deep_network = nn.Sequential(*deep_network)

        # 组合层
        self.combination = nn.Linear(input_dim + prev_dim, 1)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入特征 [batch_size, input_dim]

        Returns:
            torch.Tensor: 预测值 [batch_size]
        """
        # Cross Network
        x_cross = x
        x0 = x
        for layer in self.cross_layers:
            x_cross = x0 * layer(x_cross) + x_cross

        # Deep Network
        x_deep = self.deep_network(x)

        # 组合
        x_combined = torch.cat([x_cross, x_deep], dim=1)
        output = torch.sigmoid(self.combination(x_combined)).squeeze(1)

        return output

"""
数据加载器模块

功能：
1. 加载ML-100K数据集
2. 划分冷启动和热启动用户
3. 构建特征（用户属性、行为、物品特征）
4. 计算propensity scores
5. 生成训练/验证/测试集
"""
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import sys
sys.path.append('..')
from utils.propensity import PropensityScoreCalculator


class ML100KDataProcessor:
    """ML-100K数据处理器"""

    def __init__(self, data_path, cold_start_threshold=5):
        """
        Args:
            data_path (str): 数据集路径
            cold_start_threshold (int): 冷启动阈值
        """
        self.data_path = data_path
        self.cold_start_threshold = cold_start_threshold

        # 编码器
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.gender_encoder = LabelEncoder()
        self.occupation_encoder = LabelEncoder()
        self.genre_encoders = {}

        # 数据
        self.users_df = None
        self.items_df = None
        self.ratings_df = None
        self.interaction_matrix = None

        # 统计信息
        self.num_users = 0
        self.num_items = 0
        self.num_genres = 0

    def load_data(self):
        """加载ML-100K数据集"""
        # 加载用户数据
        # u.user: user_id | age | gender | occupation | zip_code
        user_cols = ['user_id', 'age', 'gender', 'occupation', 'zip_code']
        self.users_df = pd.read_csv(
            os.path.join(self.data_path, 'u.user'),
            sep='|',
            names=user_cols,
            encoding='latin-1'
        )

        # 加载物品数据
        # u.item: item_id | title | release_date | video_release_date | url | genres...
        item_cols = ['item_id', 'title', 'release_date', 'video_release_date', 'url']
        genre_cols = ['unknown', 'Action', 'Adventure', 'Animation', 'Children',
                      'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
                      'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance',
                      'Sci-Fi', 'Thriller', 'War', 'Western']
        item_cols.extend(genre_cols)

        self.items_df = pd.read_csv(
            os.path.join(self.data_path, 'u.item'),
            sep='|',
            names=item_cols,
            encoding='latin-1'
        )

        # 加载评分数据
        # u.data: user_id | item_id | rating | timestamp
        rating_cols = ['user_id', 'item_id', 'rating', 'timestamp']
        self.ratings_df = pd.read_csv(
            os.path.join(self.data_path, 'u.data'),
            sep='\t',
            names=rating_cols
        )

        print(f"Loaded {len(self.users_df)} users, "
              f"{len(self.items_df)} items, "
              f"{len(self.ratings_df)} ratings")

    def preprocess(self):
        """预处理数据"""
        # 编码用户ID和物品ID
        self.ratings_df['user_idx'] = self.user_encoder.fit_transform(
            self.ratings_df['user_id']
        )
        self.ratings_df['item_idx'] = self.item_encoder.fit_transform(
            self.ratings_df['item_id']
        )

        # 编码用户属性
        self.users_df['gender_idx'] = self.gender_encoder.fit_transform(
            self.users_df['gender']
        )
        self.users_df['occupation_idx'] = self.occupation_encoder.fit_transform(
            self.users_df['occupation']
        )

        # 归一化年龄
        self.users_df['age_normalized'] = (
            self.users_df['age'] - self.users_df['age'].min()
        ) / (self.users_df['age'].max() - self.users_df['age'].min())

        # 更新统计信息
        self.num_users = len(self.user_encoder.classes_)
        self.num_items = len(self.item_encoder.classes_)
        self.num_genres = 19  # ML-100K有19个类别

        print(f"Preprocessed: {self.num_users} users, {self.num_items} items")

    def build_interaction_matrix(self):
        """构建用户-物品交互矩阵"""
        # 创建二值化交互矩阵（rating >= 4视为正样本）
        self.interaction_matrix = np.zeros((self.num_users, self.num_items))

        for _, row in self.ratings_df.iterrows():
            user_idx = row['user_idx']
            item_idx = row['item_idx']
            rating = row['rating']
            # 评分>=4视为正交互
            self.interaction_matrix[user_idx, item_idx] = 1 if rating >= 4 else 0

        print(f"Built interaction matrix: {self.interaction_matrix.shape}")
        print(f"Positive interactions: {self.interaction_matrix.sum()}")

    def identify_cold_start_users(self):
        """识别冷启动和热启动用户"""
        # 计算每个用户的交互数
        user_interaction_counts = self.interaction_matrix.sum(axis=1)

        # 标记冷启动用户
        cold_start_mask = user_interaction_counts <= self.cold_start_threshold
        hot_start_mask = ~cold_start_mask

        num_cold = cold_start_mask.sum()
        num_hot = hot_start_mask.sum()

        print(f"Cold-start users: {num_cold} ({num_cold/self.num_users*100:.1f}%)")
        print(f"Hot-start users: {num_hot} ({num_hot/self.num_users*100:.1f}%)")

        return cold_start_mask, hot_start_mask

    def get_user_attributes(self, user_idx):
        """获取用户属性

        Args:
            user_idx (int): 用户索引

        Returns:
            dict: 用户属性字典
        """
        user_id = self.user_encoder.inverse_transform([user_idx])[0]
        user_row = self.users_df[self.users_df['user_id'] == user_id].iloc[0]

        return {
            'user_idx': user_idx,
            'age': user_row['age_normalized'],
            'gender': user_row['gender_idx'],
            'occupation': user_row['occupation_idx'],
        }

    def get_user_behavior(self, user_idx, max_length=50):
        """获取用户历史行为序列

        Args:
            user_idx (int): 用户索引
            max_length (int): 最大序列长度

        Returns:
            np.ndarray: 交互过的物品索引列表
        """
        # 获取该用户交互过的物品
        interacted_items = np.where(self.interaction_matrix[user_idx] > 0)[0]

        # 截断或填充到固定长度
        if len(interacted_items) > max_length:
            interacted_items = interacted_items[-max_length:]
        elif len(interacted_items) < max_length:
            # 用0填充（假设0是padding index）
            padding = np.zeros(max_length - len(interacted_items), dtype=np.int64)
            interacted_items = np.concatenate([padding, interacted_items])

        return interacted_items

    def get_item_features(self, item_idx):
        """获取物品特征

        Args:
            item_idx (int): 物品索引

        Returns:
            dict: 物品特征字典
        """
        item_id = self.item_encoder.inverse_transform([item_idx])[0]
        item_row = self.items_df[self.items_df['item_id'] == item_id].iloc[0]

        # 提取genre特征（one-hot向量）
        genre_cols = ['unknown', 'Action', 'Adventure', 'Animation', 'Children',
                      'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
                      'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance',
                      'Sci-Fi', 'Thriller', 'War', 'Western']
        genres = item_row[genre_cols].values.astype(np.float32)

        return {
            'item_idx': item_idx,
            'genres': genres,
        }


class RecommendationDataset(Dataset):
    """推荐系统数据集"""

    def __init__(self, data_processor, propensity_calculator,
                 user_indices, item_indices, labels,
                 cold_start_mask, mode='train'):
        """
        Args:
            data_processor (ML100KDataProcessor): 数据处理器
            propensity_calculator (PropensityScoreCalculator): propensity score计算器
            user_indices (list): 用户索引列表
            item_indices (list): 物品索引列表
            labels (list): 标签列表（0或1）
            cold_start_mask (np.ndarray): 冷启动用户掩码
            mode (str): 'train', 'val', or 'test'
        """
        self.data_processor = data_processor
        self.propensity_calculator = propensity_calculator
        self.user_indices = user_indices
        self.item_indices = item_indices
        self.labels = labels
        self.cold_start_mask = cold_start_mask
        self.mode = mode

    def __len__(self):
        return len(self.user_indices)

    def __getitem__(self, idx):
        """获取一个样本"""
        user_idx = self.user_indices[idx]
        item_idx = self.item_indices[idx]
        label = self.labels[idx]

        # 获取用户属性
        user_attrs = self.data_processor.get_user_attributes(user_idx)

        # 获取用户行为
        user_behavior = self.data_processor.get_user_behavior(user_idx)

        # 获取物品特征
        item_features = self.data_processor.get_item_features(item_idx)

        # 获取propensity score
        propensity_score = self.propensity_calculator.get_propensity_for_batch(
            [user_idx], [item_idx]
        )[0]

        # 判断是否是冷启动用户
        is_cold_start = self.cold_start_mask[user_idx]

        return {
            'user_idx': user_idx,
            'item_idx': item_idx,
            'age': user_attrs['age'],
            'gender': user_attrs['gender'],
            'occupation': user_attrs['occupation'],
            'behavior': user_behavior,
            'item_genres': item_features['genres'],
            'label': label,
            'propensity_score': propensity_score,
            'is_cold_start': is_cold_start,
            'behavior_count': len(np.where(user_behavior > 0)[0]),
        }


def create_dataloaders(config):
    """创建数据加载器

    Args:
        config (dict): 配置字典

    Returns:
        tuple: (train_loader, val_loader, test_loader, data_processor, propensity_calculator)
    """
    # 初始化数据处理器
    data_processor = ML100KDataProcessor(
        config['data_path'],
        config['cold_start_threshold']
    )

    # 加载和预处理数据
    data_processor.load_data()
    data_processor.preprocess()
    data_processor.build_interaction_matrix()

    # 识别冷启动用户
    cold_start_mask, hot_start_mask = data_processor.identify_cold_start_users()

    # 计算propensity scores
    propensity_calculator = PropensityScoreCalculator(eta=config['eta'])
    propensity_calculator.compute_propensity_scores(
        data_processor.interaction_matrix
    )

    # 生成训练样本（正样本 + 负样本）
    user_indices = []
    item_indices = []
    labels = []

    # 正样本：实际交互
    for _, row in data_processor.ratings_df.iterrows():
        user_idx = row['user_idx']
        item_idx = row['item_idx']
        rating = row['rating']
        if rating >= 4:  # 正样本
            user_indices.append(user_idx)
            item_indices.append(item_idx)
            labels.append(1)

    # 负样本：随机采样未交互的物品（1:1比例）
    num_positive = len(labels)
    for _ in range(num_positive):
        user_idx = np.random.randint(0, data_processor.num_users)
        # 找一个该用户未交互的物品
        uninteracted_items = np.where(
            data_processor.interaction_matrix[user_idx] == 0
        )[0]
        if len(uninteracted_items) > 0:
            item_idx = np.random.choice(uninteracted_items)
            user_indices.append(user_idx)
            item_indices.append(item_idx)
            labels.append(0)

    # 转换为numpy数组
    user_indices = np.array(user_indices)
    item_indices = np.array(item_indices)
    labels = np.array(labels)

    # 划分训练/验证/测试集 (8:1:1)
    train_ratio = config['train_ratio']
    val_ratio = config['val_ratio']

    # 先划分出测试集
    train_val_users, test_users, train_val_items, test_items, train_val_labels, test_labels = \
        train_test_split(user_indices, item_indices, labels,
                         test_size=config['test_ratio'], random_state=config['seed'])

    # 再划分训练和验证集
    val_size = val_ratio / (train_ratio + val_ratio)
    train_users, val_users, train_items, val_items, train_labels, val_labels = \
        train_test_split(train_val_users, train_val_items, train_val_labels,
                         test_size=val_size, random_state=config['seed'])

    # 创建数据集
    train_dataset = RecommendationDataset(
        data_processor, propensity_calculator,
        train_users, train_items, train_labels,
        cold_start_mask, mode='train'
    )

    val_dataset = RecommendationDataset(
        data_processor, propensity_calculator,
        val_users, val_items, val_labels,
        cold_start_mask, mode='val'
    )

    test_dataset = RecommendationDataset(
        data_processor, propensity_calculator,
        test_users, test_items, test_labels,
        cold_start_mask, mode='test'
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers']
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers']
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    return train_loader, val_loader, test_loader, data_processor, propensity_calculator

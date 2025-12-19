# MAIL+ 推荐系统改进框架

基于MAIL框架，融合CauseRec的反事实行为生成和DR-VAE的无偏学习机制，构建一个改进的冷启动推荐系统。

## 核心创新

1. **在自编码器隐空间进行反事实行为生成**（借鉴CauseRec）
2. **引入无偏对比学习损失**（结合DR-VAE的去偏思想）
3. **对热启动用户生成去噪行为以提升推荐效果**

## 项目结构

```
MAIL_plus/
├── data/
│   ├── __init__.py
│   ├── data_loader.py          # 数据加载器
│   └── ml-100k/                # ML-100K数据集（需下载）
├── models/
│   ├── __init__.py
│   ├── zero_shot_tower.py      # Zero-Shot Tower核心模块
│   ├── ranking_tower.py        # Ranking Tower模块
│   ├── counterfactual.py       # 反事实生成模块
│   └── loss_functions.py       # 损失函数
├── utils/
│   ├── __init__.py
│   ├── propensity.py           # Propensity score计算
│   └── metrics.py              # 评估指标
├── config.py                   # 配置文件
├── train.py                    # 训练脚本
├── evaluate.py                 # 评估脚本
├── main.py                     # 主入口
├── requirements.txt            # 依赖包
└── README.md                   # 本文件
```

## 环境要求

- Python 3.7+
- PyTorch 1.8+
- CUDA 10.2+ (可选，用于GPU加速)

## 安装

1. 克隆项目：
```bash
cd MAIL_plus
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 下载ML-100K数据集：
```bash
mkdir -p data/ml-100k
cd data/ml-100k
wget http://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip
mv ml-100k/* .
rm -rf ml-100k ml-100k.zip
cd ../..
```

## 快速开始

### 训练模型

使用默认参数训练：
```bash
python main.py --mode train
```

自定义参数训练：
```bash
python main.py --mode train \
    --epochs 50 \
    --batch-size 256 \
    --hidden-dim 512 \
    --lambda-contrast 1.0
```

### 评估模型

在测试集上评估：
```bash
python main.py --mode eval \
    --checkpoint ./checkpoints/best_model.pth \
    --compare-baseline \
    --save-results
```

### 训练并评估

一键完成训练和评估：
```bash
python main.py --mode train_eval
```

## 命令行参数

### 主要操作
- `--mode`: 运行模式，可选 `train`, `eval`, `train_eval`

### 数据相关
- `--data-path`: ML-100K数据集路径（默认：`./data/ml-100k/`）
- `--cold-start-threshold`: 冷启动阈值（默认：5）

### 模型相关
- `--embedding-dim`: 嵌入维度（默认：32）
- `--hidden-dim`: 隐层维度（默认：512）

### 训练相关
- `--batch-size`: 批大小（默认：256）
- `--epochs`: 训练轮数（默认：50）
- `--lr-zst`: Zero-Shot Tower学习率（默认：0.001）
- `--lr-rt`: Ranking Tower学习率（默认：0.001）
- `--dropout`: Dropout率（默认：0.5）

### 损失权重
- `--lambda-mmd`: MMD损失权重（默认：1.0）
- `--lambda-contrast`: 对比损失权重（默认：1.0）

### 反事实生成
- `--concept-replace-ratio`: 概念替换比例（默认：0.5）
- `--memory-queue-size`: Memory queue大小（默认：1024）
- `--temperature`: 对比学习温度（默认：0.1）

### 其他
- `--seed`: 随机种子（默认：42）
- `--device`: 设备选择，可选 `auto`, `cuda`, `cpu`

## 框架架构

### 1. Zero-Shot Tower

包含双自编码器结构：
- **Attribute AutoEncoder**: `h_a -> p_s -> (â, v̂)`
- **Behavior AutoEncoder**: `h_v -> q_s -> (â, v̂)`

核心功能：
- 为冷启动用户生成虚拟行为
- 为热启动用户去噪行为
- 反事实概念识别与变换

### 2. Ranking Tower

Model-agnostic设计，支持：
- 简单MLP
- Deep & Cross Network (DCN)
- 其他自定义架构

### 3. 损失函数

**Zero-Shot Tower损失**：
```
L_zst = L_unbiased_recon + L_unbiased_cross + λ_mmd * L_mmd + λ_contrast * L_contrastive
```

- `L_unbiased_recon`: 无偏自重构损失（基于propensity score）
- `L_unbiased_cross`: 无偏交叉重构损失
- `L_mmd`: 最大均值差异（对齐p_s和q_s分布）
- `L_contrastive`: 反事实对比损失（核心创新）

**Ranking Tower损失**：
```
L_rt = Binary Cross Entropy
```

### 4. 训练策略

双优化器训练（参考MAIL）：
1. 在热启动用户上训练Zero-Shot Tower
2. 为所有用户生成/去噪行为
3. 在所有用户上训练Ranking Tower
4. 更新反事实概念memory queue

## 评估指标

分别在冷启动和热启动用户上评估：
- **AUC**: Area Under ROC Curve
- **NDCG@K**: Normalized Discounted Cumulative Gain (K=10, 20)
- **Recall@K**: Recall at K (K=10, 20)
- **Precision@K**: Precision at K (K=10, 20)

## 预期结果

在ML-100K数据集上，相比baseline（MAIL-Base）预期提升：

| 用户类型 | AUC提升 | NDCG@10提升 | Recall@10提升 |
|---------|---------|-------------|---------------|
| 冷启动  | +2~3%   | +3~5%       | +3~5%         |
| 热启动  | +1~2%   | +2~3%       | +2~3%         |

## 核心技术细节

### 反事实概念识别

在隐空间识别两类概念：
- **Indispensable concepts**: 对推荐至关重要的特征维度
- **Dispensable concepts**: 可替换的噪声特征维度

### 去噪机制

对热启动用户：
1. 编码属性和噪声行为到隐空间 `p_s`, `q_s`
2. 识别`q_s`中的噪声概念（dispensable）
3. 用`p_s`中的对应维度替换噪声
4. 解码得到去噪行为

### 对比学习样本构造

**冷启动用户**：
- 正样本：(生成行为, 目标物品)
- 负样本：(生成行为, 负样本物品)

**热启动用户**：
- 正样本：(原始行为, 去噪行为)
- 负样本：(原始行为, 破坏性反事实行为)

## 实现注意事项

1. **Propensity score计算**: 添加小常数ε=1e-6避免除零
2. **Memory queue管理**: 使用FIFO队列存储历史概念
3. **梯度隔离**: Zero-Shot Tower梯度不传播到embedding layer
4. **数值稳定性**: 对比损失使用log-sum-exp技巧
5. **正则化**: L2正则（weight_decay=1e-5）避免过拟合

## 许可

MIT License
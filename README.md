# BDMI Quant Competition Solution

本仓库包含了 BDMI 量化交易比赛的完整解决方案。我们的策略采用了 **Stacking 集成学习** 框架，结合了 **DeepLOB**（深度学习特征提取）和 **XGBoost**（梯度提升决策树），实现了稳健且高收益的交易信号预测。

## 📂 项目结构

```
BDMI-Quant/
├── data/                   # 原始 LOB 快照数据
├── checkpoints/            # 训练好的模型权重
│   ├── DeepLOB_Attn_Dropout/
│   └── XGB_Stacking/
├── experiments/            # 实验记录与代码
├── models/                 # 深度学习模型定义 (DeepLOB, GRU)
├── submission_package/     # 最终提交包 (用于比赛提交)
├── utils/                  # 数据加载与预处理工具
├── train_deep_model.py     # DeepLOB 训练脚本
├── train_stacking.py       # XGBoost 训练与 Stacking 脚本
├── evaluate_stacking.py    # 集成模型评估脚本
├── REPORT.md               # 详细的实验报告
└── requirements.txt        # 项目依赖
```

## 🚀 快速开始

### 1. 环境配置
```bash
pip install -r requirements.txt
```

### 2. 数据准备
请确保比赛提供的 `.csv` 数据文件存放在 `data/` 目录下。

### 3. 复现流程

#### 第一步：训练 DeepLOB 特征提取器
```bash
python train_deep_model.py --model deeplob --epochs 50 --batch_size 64 --lr 1e-4
```
此步骤会训练一个 DeepLOB 分类模型，权重保存在 `checkpoints/DeepLOB_Attn_Dropout/best_model.pth`。

#### 第二步：训练 XGBoost Stacking 模型
```bash
python train_stacking.py --deep_model_path checkpoints/DeepLOB_Attn_Dropout/best_model.pth
```
此脚本会：
1. 加载训练好的 DeepLOB 模型。
2. 提取所有样本的 Deep Features (64维)。
3. 计算手工特征 (OFI, WMP, RSI 等)。
4. 训练 3 个不同种子的 XGBoost 模型。
5. 保存模型到 `checkpoints/XGB_Stacking/`。

#### 第三步：评估模型
```bash
python evaluate_stacking.py
```
输出最终的 PnL、Precision 和 Recall 指标。

## 📦 提交说明

最终的提交文件位于 `submission_package/` 目录。该目录包含了：
- `Predictor.py`: 核心推理代码。
- `model.py`: 模型定义。
- `config.json`: 评测配置 (Batch=256)。
- `*.pth` / `*.json`: 模型权重文件。

**打包方式**：
进入 `submission_package` 目录，选中所有文件（不要包含外层文件夹），压缩为 `.zip` 文件即可上传。

## 📊 核心策略

详见 [REPORT.md](REPORT.md)。

简单来说，我们的策略利用 DeepLOB 强大的时空特征提取能力，将其输出作为“超级特征”，输入到 XGBoost 集成模型中进行最终决策。这种方法有效地结合了深度学习的表征能力和树模型的鲁棒性。

## 📈 性能指标

- **PnL per Trade**: 0.001998
- **Precision**: 68.18%
- **Recall**: 3.04%

- `train_deep_model.py`: 训练与验证脚本

## 运行方法

1. 确保数据在 `../data` 目录下 (相对于 src 目录)。
2. 安装依赖:
   ```bash
   pip install torch pandas numpy tqdm scikit-learn matplotlib
   ```
3. 运行训练:
   ```bash
   cd src
   python train_deep_model.py --epochs 20 --batch_size 128 --data_dir ../data
   ```

## 策略说明
- 模型会输出 5 个时间跨度 (5, 10, 20, 40, 60 tick) 的预测。
- 验证过程中会计算每个跨度的 **Average PnL** 和 **F0.5 Score**。
- 默认使用阈值 0.6 进行过滤 (即置信度 > 0.6 才出手)。
- 最佳模型会保存在 `checkpoints/best_model.pth`。

# BDMI Quant 竞赛代码实现细节文档

本文档详细说明了本项目的代码实现细节，包括数据预处理、模型架构、训练策略以及推理流程。

## 1. 数据预处理 (Data Preprocessing)

数据处理逻辑主要位于 `utils/dataset.py` 中的 `LOBDataset` 类。

### 1.1 数据加载与划分
- **数据源**: 读取 `data/` 目录下所有 `snapshot_sym*_date*_*.csv` 文件。
- **排序**: 文件按 `sym` (股票代码) -> `date` (日期) -> `am/pm` (上午/下午) 的顺序排列，确保时间序列的连续性。
- **训练/验证划分**:
  - 计算总天数 `total_days`。
  - 按照 `train_ratio` (默认 0.8) 将前 80% 的天数作为训练集，后 20% 作为验证集。
  - 这种按天划分的方式避免了数据泄露 (Data Leakage)。

### 1.2 特征工程 (Feature Engineering)
对于每个快照文件，我们提取并构建了以下特征 (共 25 维)：

1.  **基础特征**:
    - `n_close`: 收盘价
    - `n_midprice`: 中间价
    - `amount_delta`: 成交额变化量 (经过 `log1p` 处理: $\log(x+1)$)

2.  **五档量价特征** (Level 1-5):
    - `n_bid[1-5]`: 买一到买五价
    - `n_bsize[1-5]`: 买一到买五量
    - `n_ask[1-5]`: 卖一到卖五价
    - `n_asize[1-5]`: 卖一到卖五量

3.  **衍生特征 (Derived Features)**:
    - **Spread (买卖价差)**:
      - **定义**: 卖一价 (Ask1) 与买一价 (Bid1) 之差。
      - **公式**: `Spread = n_ask1 - n_bid1`
      - **含义**: 反映了市场的流动性和交易成本。价差越小，流动性越好；价差突然扩大通常预示着波动率上升或流动性枯竭。
    - **Imbalance (订单簿不平衡度)**:
      - **定义**: 买一量与卖一量的相对差异，衡量买卖压力的失衡程度。
      - **公式**:
        $$ \text{Imbalance} = \frac{\text{BidQty}_1 - \text{AskQty}_1}{\text{BidQty}_1 + \text{AskQty}_1 + \epsilon} $$
      - **含义**:
        - **值域**: $[-1, 1]$。
        - **正值**: 表示买单量大于卖单量，市场存在买入压力，价格可能上涨。
        - **负值**: 表示卖单量大于买单量，市场存在抛压，价格可能下跌。
        - 这是一个对于短时价格预测极具预测力的微观结构特征。

### 1.3 样本构建 (Sample Construction)
- **滑动窗口**: 使用长度为 100 的滑动窗口 (`window_size=100`)。
- **输入形状**: `(100, 25)`，即过去 100 个 tick 的 25 维特征。
- **标签 (Labels)**: 对应窗口最后一个时间点 $t$ 的标签，预测未来 $t+n$ 时刻的涨跌。
- **未来收益 (Future Returns)**: 预先计算 `mid_price[t+n] - mid_price[t]`，用于后续计算 PnL。

---

## 2. 模型架构 (Model Architecture)

### 2.1 DeepLOB (Deep Limit Order Book)
代码位于 `models/deeplob.py`。这是一个结合了 CNN 和 LSTM 的混合模型，专门用于处理 LOB 数据。

#### 架构细节:
1.  **输入层**: 接收 `(Batch, 100, 25)` 的张量。
2.  **卷积块 (Convolutional Blocks)**:
    - 3 个连续的卷积块，每个包含：
      - `Conv1d`: 提取时间维度上的局部特征。
      - `BatchNorm1d`: 归一化，加速收敛。
      - `LeakyReLU`: 激活函数。
      - `MaxPool1d`: 下采样 (步长为 2)，序列长度从 100 -> 50 -> 25 -> 12。
      - `Dropout`: 防止过拟合。
3.  **简化版 Inception 模块**:
    - 在特征维度上进行混合，保持序列长度不变 (12)。
4.  **LSTM 层**:
    - 处理时间序列依赖。
    - 输入序列长度 12，隐藏层维度 64。
5.  **Temporal Attention (时间注意力机制)**:
    - 对 LSTM 输出的所有时间步进行加权求和，自动关注最重要的时间点。
    - **输出**: 一个 **64 维的全局特征向量 (Deep Feature)**。
    - **表征内容**: 该向量高度压缩了过去 100 个 tick 的市场状态信息，包含了：
      - **微观结构特征**: 由 CNN 提取的买卖盘口形状、密度分布等空间特征。
      - **时序演变特征**: 由 LSTM 捕捉的挂单撤单流、价格趋势等动态变化。
      - **关键时刻聚焦**: Attention 机制确保了特征向量更侧重于那些对未来价格变动有显著影响的关键信息（如大单成交、盘口突变点）。
      - 这个 64 维向量随后被用作 XGBoost Stacking 模型的输入（"超级特征"）。
6.  **多头输出 (Multi-head Output)**:
    - 5 个独立的 `Linear` 层，分别对应 5 个预测跨度 (5, 10, 20, 40, 60 ticks)。
    - 每个头输出 3 个类别的 Logits (Down, Flat, Up)。

### 2.2 XGBoost 
代码位于 `train_xgb.py`。

- **策略**: 参考 **Stacking** 策略，将 DeepLOB 视为特征提取器，XGBoost 视为最终决策器。
- **输入特征**:
  - **Deep Features (64维)**: 来自 DeepLOB Attention 层的输出向量。
  - **手工特征**: 原始的 25 维 LOB 特征 + 额外的统计特征 (如 OFI, WMP, RSI, Rolling Stats 等)。
- **训练目标**: **回归任务 (Regression)**。
  - 目标变量: 未来 20 个 tick 的收益率 (`Horizon=20`)。
  - 损失函数: `reg:squarederror` (均方误差)。
- **集成策略**:
  - 训练 3 个不同随机种子 (42, 43, 44) 的 XGBoost 模型。
  - 最终预测值为 3 个模型输出的 **平均值**。
- **超参数**:
  - `max_depth=8`: 较深的树以捕捉复杂交互。
  - `reg_lambda=5`: 较强的 L2 正则化防止过拟合。
  - `subsample=0.9`, `colsample_bytree=0.9`: 随机采样增加鲁棒性。

---

## 3. 训练策略 (Training Strategy)

本方案采用 **两阶段训练 (Two-Stage Training)** 策略。

### 3.1 第一阶段: DeepLOB 特征提取器训练
代码位于 `train.py`。
- **目标**: 训练 DeepLOB 模型以提取高质量的时空特征。
- **损失函数**: 多任务加权交叉熵 (Multi-task Weighted CrossEntropy)。
  - 同时预测 5 个跨度 (5, 10, 20, 40, 60 ticks)。
  - 类别权重 `[2.0, 1.0, 2.0]` (Down, Flat, Up) 以对抗类别不平衡。
- **优化器**: AdamW (`lr=1e-3`, `weight_decay=1e-3`) + CosineAnnealingLR。
- **产出**: 训练完成后，提取验证集表现最好的模型，取其 **Attention 层输出的 64 维向量** 作为 "Deep Features"。

### 3.2 第二阶段: XGBoost 训练
代码位于 `train_xgb.py`。
- **目标**: 结合深度特征与手工特征，进行更精准的回归预测。
- **输入**: 
  - **Deep Features (64维)**: 来自 DeepLOB 的 Attention Context Vector。
  - **Hand-crafted Features**: 除了原始的 25 维 LOB 特征外，还构建了以下高级统计特征：
    1.  **市场微观结构特征 (Microstructure)**:
        - **WMP (Volume-Weighted Mid Price)**: 成交量加权中间价，更能反映真实成交倾向。
        - **WMP Divergence**: WMP 与中间价的偏离度。
        - **Depth Imbalance**: 综合前 5 档的买卖压力不平衡度。
        - **LOB Slope**: 盘口斜率，衡量订单簿的陡峭程度和流动性。
    2.  **订单流特征 (Order Flow)**:
        - **OFI (Order Flow Imbalance)**: 通过比较前后时刻的买卖价量变化，推断隐蔽的净买入/卖出意图。
    3.  **技术指标与滚动统计 (Technical & Rolling)**:
        - **RSI**: 相对强弱指数，判断超买超卖。
 +       - **Bollinger Position**: 价格在布林带中的位置 (Z-Score)。
        - **Volatility**: 滚动窗口内的价格标准差。
        - **Skewness & Kurtosis**: 价格分布的偏度和峰度，捕捉极端行情风险。
    4.  **时序演变特征 (Temporal)**:
        - **Acceleration**: 价格变化率 (ROC) 的差分，即加速度。
        - **Lagged Features**: 关键特征 (OFI, Imbalance 等) 的滞后值，捕捉时间演变模式。
- **模型配置**:
  - **模式**: 回归 (Regression)，预测具体的未来收益率 (`reg:squarederror`)。
  - **目标 Horizon**: 20 ticks (实验表明此跨度下可预测性与收益平衡最佳)。
  - **集成 (Ensemble)**: 训练 3 个不同随机种子 (42, 43, 44) 的 XGBoost 模型。
- **超参数**: 经过随机搜索优化 (`max_depth=8`, `eta=0.1`, `subsample=0.9`, `reg_lambda=5`)。

---

## 4. 推理与决策 (Inference & Decision)

代码位于 `evaluate_ensemble.py`。

### 4.1 集成推理 (Ensemble Inference)
1.  **特征准备**: 对新样本提取 Deep Features 并拼接手工特征。
2.  **模型预测**: 并行运行 3 个训练好的 XGBoost 回归模型。
3.  **结果聚合**: 取 3 个模型预测值的 **平均值 (Average)** 作为最终的预测收益率 $\hat{r}$。

### 4.2 确定阈值 (Dynamic Thresholding)
为了将回归预测转化为交易信号，我们需要确定一个开仓阈值 $\theta$。
- **搜索策略**: 在验证集上遍历阈值 $\theta \in [0, \max(|\hat{r}|)]$。
- **约束条件**: **Recall $\ge$ 3%** (确保交易频率，避免过拟合极少数样本)。
- **优化目标**: 最大化 **PnL per Trade** (单笔交易平均收益)。

### 4.3 最终信号生成
对于每个样本的预测收益率 $\hat{r}$ 和最优阈值 $\theta^*$：
- **买入 (Long)**: 若 $\hat{r} > \theta^*$
- **卖出 (Short)**: 若 $\hat{r} < -\theta^*$
- **观望 (Hold)**: 否则保持仓位不变

### 4.4 验证集确定的超参数及本地运行结果

Best Ensemble Result (Recall >= 3%)
Threshold:   0.001703
Recall:      3.0375%
Precision:   68.1841%
PnL / Trade: 0.00199771

---

## 5. 总结
本方案的核心优势在于：
1. **DeepLOB**: 能够自动提取 LOB 数据中复杂的时空特征。
2. **Attention**: 增强了模型对关键时间点的捕捉能力。
3. **Stacking**: 结合了深度学习的表征能力和 XGBoost 的鲁棒性。
4. **动态阈值**: 通过在验证集上搜索最佳阈值，实现了风险与收益的平衡。

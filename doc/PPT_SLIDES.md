# BDMI Quant 竞赛答辩 PPT 大纲

本 PPT 大纲基于技术汇报版文档生成，共计 8 页幻灯片，控制在 6 分钟内完成。

---

## Slide 1: 封面 (Title Slide)
*   **标题**: 基于 DeepLOB 与 Stacking 集成的量化交易策略
*   **副标题**: BDMI Quant 竞赛解决方案
*   **汇报人**: [您的名字/团队名]
*   **日期**: 2025年12月
*   *(配图: 简单的架构示意图或项目 Logo)*

---

## Slide 2: 整体技术架构 (Overall Architecture)
**核心思路**: 两阶段 Stacking 集成学习框架
1.  **Stage 1: 特征提取器 (Feature Extractor)**
    *   模型: **DeepLOB + Attention**
    *   作用: 从原始 LOB 数据中提取非线性时空特征 (Deep Features)。
2.  **Stage 2: 决策回归器 (Decision Regressor)**
    *   模型: **XGBoost Ensemble**
    *   作用: 结合深度特征与手工统计特征，预测未来收益率。
*   *(配图: 双流架构图，左边是 DeepLOB 网络，右边是 XGBoost，中间通过 Feature Vector 连接)*

---

## Slide 3: 数据与特征工程 (Data & Features)
**输入**: 100 tick 滑动窗口 (5档量价数据)

**混合特征池 (Hybrid Features)**:
*   **手工特征 (25维)**:
    *   基础: 收盘价、中间价、成交量 (Log变换)、五档量价。
    *   **关键衍生特征**:
        *   **Imbalance**: $\frac{Bid-Ask}{Bid+Ask}$ (衡量买卖压力差)。
        *   **Spread**: $Ask - Bid$ (衡量流动性)。
*   **深度特征 (64维)**:
    *   来源: DeepLOB Attention 层输出。
    *   含义: 高度压缩的市场微观结构状态向量。
*   *(配图建议: 左侧展示 LOB 5档数据快照的可视化，右侧列出关键特征公式，中间用箭头表示提取过程)*

---

## Slide 4: DeepLOB 模型细节 (Stage 1)
**网络结构**: CNN + LSTM + Attention
1.  **CNN 模块**: 提取盘口形状的空间特征 (微观结构)。
2.  **LSTM 模块**: 捕捉挂单流的时序演变 (动态趋势)。
3.  **Temporal Attention (核心亮点)**:
    *   机制: 自动对过去 100 个 tick 加权。
    *   效果: 聚焦关键变盘点 (如大单成交瞬间)，忽略噪声。

**训练策略**:
*   **多任务学习**: 同时预测未来 5, 10, 20, 40, 60 ticks。
*   **类别加权**: 对抗数据不平衡，强制关注稀疏交易机会。
*   *(配图建议: DeepLOB 网络拓扑图，重点高亮 Temporal Attention 模块与 Inception 结构)*

---

## Slide 5: XGBoost 回归集成 (Stage 2)
**模型定位**: 最终决策器 (Regressor)

**训练配置**:
*   **目标**: **回归任务** (预测未来 20 ticks 收益率)。
*   **输入**: 25维 基础特征 + **经济学统计量** + 64维 Deep Features。
    *   **经济学统计量**:
        *   **OFI (Order Flow Imbalance)**: 订单流不平衡，捕捉买卖意愿的动态变化。
        *   **技术指标**: RSI (相对强弱), Bollinger Bands (布林带位置), ROC (变动率)。
        *   **高阶矩**: Rolling Skewness (偏度), Kurtosis (峰度)，捕捉价格分布的非正态性。
        *   **微观结构**: WMP (加权中间价), Depth Imbalance (5档深度不平衡), Slope (盘口斜率)。
*   **损失函数**: MSE (`reg:squarederror`)。

**集成策略 (Ensemble)**:
*   训练 3 个不同随机种子 (Seed 42, 43, 44) 的模型。
*   **预测**: 取 3 个模型输出的 **平均值**。
*   **优势**: 显著降低方差，提升模型在未见数据上的鲁棒性。
*   *(配图建议: XGBoost 特征重要性 (Feature Importance) 条形图，展示 Deep Features 与 OFI/WMP 等特征的贡献排名)*

---

## Slide 6: 推理与决策逻辑 (Inference)
**从预测到交易**:
1.  **集成推理**: 获得预测收益率 $\hat{r}$ (连续值)。
2.  **动态阈值搜索 (Dynamic Thresholding)**:
    *   **方法**: 在验证集上遍历阈值 $\theta$。
    *   **优化目标**: Maximize **PnL per Trade**。
    *   **约束**: **Recall $\ge$ 3%** (保证最低交易频次)。
3.  **最终信号**:
    *   **买入**: $\hat{r} > \theta^*$
    *   **卖出**: $\hat{r} < -\theta^*$
    *   **仓位不变**: 其他
*   *(配图建议: 预测收益率分布直方图 (Histogram)，在左右两侧画出 $\pm \theta$ 截断线，标注出"交易区"与"观望区")*

---

## Slide 7: 结果与核心优势 (Results & Advantages)
**本地运行结果 (Local Evaluation)**:
*   **PnL per Trade**: **0.001998**
*   **Precision**: **68.18%** (高胜率，得益于回归模型的置信度过滤)
*   **Recall**: **3.04%** (满足 $\ge$ 3% 的交易频次约束)

| 模型版本 | 单笔收益 (PnL/Trade) | 交易频次 (Recall) | 胜率 (Precision) | 提升幅度 |
| --- | --- | --- | --- | --- |
DeepLOB (Attn+Drop) | 0.001674 | 3.02% | 54.38%	| - |
Stacking (Single) | 0.001910 | 3.18% | 66.92% | +14.1% |
Stacking (Ensemble) | 0.001998 | 3.04% | 68.18% | +19.3% |

*(配图建议: 累计收益率 (Cumulative PnL) 走势对比图，展示 Stacking 策略曲线如何跑赢 Baseline)*

**核心优势分析**:
1.  **多模态特征融合**: 结合 DeepLOB 提取的隐式时空表征与 OFI/高阶矩等显式经济统计特征，旨在实现对市场微观结构的全面刻画。
2.  **置信度驱动决策**: 采用回归预测配合动态阈值机制，有助于筛选高期望收益机会，优化风险收益比。
3.  **集成泛化增强**: Stacking 集成策略通过模型平均降低预测方差，改善系统在未见数据上的泛化能力与鲁棒性。

---

## Slide 8: 不足与展望 (Limitations & Future Work)
**当前局限性**:

1.  **计算延迟**:
    *   DeepLOB 特征提取涉及复杂神经网络计算，在实盘高频场景下可能存在延迟瓶颈。
2.  **对阈值敏感**:
    *   策略表现高度依赖于动态阈值 $\theta$ 的选取，需引入更稳健的自适应阈值机制。
3.  **超参数调优**：
    *   模型超参数选择上仍有调优空间，当前部分超参数为限定范围内随机选择取优得到，可进行更全面的搜索。
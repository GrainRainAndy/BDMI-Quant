# 赛事评分标准与策略指南 (修正版)

基于赛事方答疑对话，本文件总结了实际的评分倾向与优化目标，替代 `rule.md` 中的原始公式。

## 1. 核心评分指标

最终排名采用 **分项排序综合打分法**，各指标权重如下：

| 指标 | 权重 | 说明 |
| :--- | :--- | :--- |
| **Average PnL** | **50%** | **平均单次收益**。核心指标，决定胜负的关键。 |
| **F0.5 Score** | **30%** | 侧重查准率 (Precision) 的分类得分。 |
| **报告与答辩** | 20% | 主观评分。 |

## 2. 硬性约束与建议目标

*   **Recall (召回率) >= 3%**：这是硬性门槛。不能为了追求高胜率而过度放弃交易机会。
*   **F0.5 Score >= 0.3**：官方建议的及格线，理想目标是 **> 0.4**。
*   **策略倾向**：**T+0 交易风格**。即“只在非常有把握的时候预测涨跌，追求准确率和 PnL_average”。

## 3. 指标计算公式

### Average PnL (平均单次收益)
$$
\text{Average PnL} = \frac{\sum \text{PnL}_{\text{long}} + \sum \text{PnL}_{\text{short}}}{N_{\text{pred\_up}} + N_{\text{pred\_down}}}
$$
*   **做多收益 ($\text{PnL}_{\text{long}}$)**: 预测为涨 (Label 2) 时，$\text{MidPrice}_{t+n} - \text{MidPrice}_t$
*   **做空收益 ($\text{PnL}_{\text{short}}$)**: 预测为跌 (Label 0) 时，$\text{MidPrice}_t - \text{MidPrice}_{t+n}$
*   **分母**: 仅包含预测为涨或跌的总次数，预测为平 (Label 1) 不计入。

### F0.5 Score
$$
F_{0.5} = \frac{(1 + 0.5^2) \cdot \text{Precision} \cdot \text{Recall}}{0.5^2 \cdot \text{Precision} + \text{Recall}}
$$
*   **Precision (查准率)**: $\frac{TP}{TP + FP}$
*   **Recall (召回率)**: $\frac{TP}{TP + FN}$
*   注：通常针对 Label 0 和 Label 2 分别计算后取平均，或关注加权平均。

## 4. 策略调整建议

1.  **优化目标**：在满足 `Recall >= 3%` 和 `F0.5 >= 0.3` 的约束下，最大化 `Average PnL`。
2.  **标签选择**：
    *   虽然 Label 5 (短周期) 容易预测准确，但单次收益薄。
    *   **重点关注 Label 20/40**：中长周期可能提供更高的 PnL 上限，是提分的关键。
3.  **阈值过滤 (Thresholding)**：
    *   模型输出概率后，不要直接 argmax。
    *   设置高置信度阈值 $\theta$ (如 0.6, 0.7)，只在 $P(\text{涨}) > \theta$ 或 $P(\text{跌}) > \theta$ 时出手。
    *   通过网格搜索找到最佳 $\theta$，平衡 PnL 和 Recall。

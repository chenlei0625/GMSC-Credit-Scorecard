# Give Me Some Credit — 信用评分卡模型报告

## 一、项目概述

- **数据集来源**：Kaggle Give Me Some Credit 竞赛
- **目标变量**：`SeriousDlqin2yrs` — 借款人是否逾期90天以上（1=违约，0=正常）
- **样本量**：训练集 150,000 条，测试集 101,503 条
- **业务背景**：预测借款人违约风险，帮助金融机构在放贷前识别高风险客户

## 二、数据清洗

### 异常值处理

| 问题 | 处理方式 |
|------|---------|
| 年龄=0（1条） | 直接删除 |
| 额度使用率>1（3321条） | 上限截断为1 |
| 逾期次数=98（264条） | 视为缺失代号，改为空值后用0填充 |

### 缺失值填充

| 字段 | 缺失比例 | 填充方式 |
|------|---------|---------|
| 月收入 | 19.8% | 中位数（5400元）填充 |
| 家属人数 | 2.6% | 中位数（0）填充 |

### 数据集特征

- **坏账率**：6.68%（15万条中约1万条违约）
- **类别严重不平衡**：好:坏 ≈ 14:1

## 三、特征工程

构造了6个新特征：

| 特征 | 构造方式 | 业务含义 |
|------|---------|---------|
| UtilTimesLines | 额度使用率 × 信贷笔数 | 信贷使用压力 |
| DebtPerIncome | 负债率 ÷ 月收入 | 收入负债压力 |
| DelinquencyScore | 逾期次数×权重（30天×1+60天×2+90天×3） | 逾期严重程度 |
| TotalLateTimes | 三种逾期次数之和 | 历史逾期总次数 |
| HasDelinquency | 是否逾过期（0/1） | 逾期行为标记 |
| AgeBand | 年龄分箱（<30/30-45/45-60/>60） | 年龄分段 |

最终特征数量：**16个**（原始11个 + 新构造6个 - 删除目标列1个）

## 四、模型训练与评估

### 训练设置

- **数据划分**：80% 训练 / 20% 验证
- **样本不平衡处理**：
  - 随机森林：`class_weight='balanced'`
  - XGBoost：`scale_pos_weight=14`

### 模型性能对比

| 模型 | AUC | KS | 召回率 | 准确率 |
|------|-----|-----|--------|-------|
| 逻辑回归 | 0.8212 | 0.4990 | 15.52% | 93.73% |
| 随机森林 | 0.8528 | 0.5545 | 70.95% | 82.90% |
| **XGBoost** | **0.8568** | **0.5677** | **75.86%** | 80.31% |

### ROC 曲线

![ROC曲线](roc_curve.png)

三种模型中 XGBoost 的 AUC 最高（0.8568），曲线最贴近左上角。

### KS 曲线

![KS曲线](ks_curve.png)

KS 值衡量模型区分好坏客户的最大差距，XGBoost 的 KS=0.5677 为最优。

## 五、特征重要性

### LR 特征重要性（|系数|）

逻辑回归的 Top 5 特征：**AgeBand > HasDelinquency > NumberRealEstateLoansOrLines > UtilTimesLines > TotalLateTimes**

### RF 特征重要性（不纯度下降）

随机森林的 Top 5 特征：**RevolvingUtilizationOfUnsecuredLines > TotalLateTimes > DelinquencyScore > HasDelinquency > UtilTimesLines**

### 两模型交集

三个特征被 LR 和 RF 一致认为重要：

- **HasDelinquency**（是否逾过期）— 逾期记录是最强违约信号
- **TotalLateTimes**（逾期总次数）— 逾期次数越多风险越高
- **UtilTimesLines**（额度压力）— 高额度使用率+多笔信贷同时出现是危险信号

![特征重要性](feature_importance.png)

## 六、模型可解释性（SHAP）

![SHAP Summary Plot](shap_summary.png)

SHAP summary plot 显示特征对违约预测的影响方向：

- **HasDelinquency**：有逾期记录 → 正向推高违约风险；无逾期记录 → 降低违约风险
- **RevolvingUtilizationOfUnsecuredLines**：额度使用率越高 → 违约风险越高，呈连续正相关
- **TotalLateTimes / DelinquencyScore**：逾期越多 → 风险越高

## 七、结论与选型

1. **最优模型**：XGBoost（AUC=0.8568，召回率=75.86%）
2. **选型理由**：风控场景下漏掉坏人的代价远大于误伤好人的成本，召回率是最关键指标。XGBoost 比 LR 多抓 60% 的坏人，比 RF 多抓 5%
3. **核心信号**：三个独立模型一致认为逾期记录和额度使用率是最强预测因子，这两个信号在不同模型框架下都稳定有效
4. **改进方向**：
   - 调优 XGBoost 的超参数（树深度、学习率、正则化）
   - 尝试更复杂的特征工程（WOE编码、分箱）
   - 集成模型（Stacking LR + RF + XGB）

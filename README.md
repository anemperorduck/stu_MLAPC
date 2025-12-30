# stu_MLAPC

## 介绍
通过6种机器学习模型：逻辑回归，支持向量机，决策树，随机森林，K近邻，高斯朴素贝叶斯和两种深度学习模型卷积神经网络（CNN）与多层感知机（mlp）等模型实现分类任务，全面对比不同模型在不同数据集上的准确率、精确率、召回率、F1 分数等性能指标。探究模型复杂度、处理数据特征的能力等因素对模型表现的影响，从而明确各个模型的优势和短板。

## 任务
完成四个不同模块的数据集（MINIST、CIFAR-10、IMDb、THUCNews）在6种机器学习模型（逻辑回归，决策树，随机森林，K近邻，高斯朴素贝叶斯，支持向量机）和2种深度学习模型（mlp、CNN）下的表现效果。
性能指标：
- Accuracy 准确率

- Precision 精确率
- Recall 召回率
- F1_score

## 目录结构
~~~
```
project-root/
|-MINIST		# 手写数字识别数据集
|    |-data		# 存储原数据集或预处理数据集
|    |-models	# 模型存储
|    |-utils		# 工具类
|    |-plot		# 性能指标图示
|        |-Accuracy
|            |-accuracy_LR.jpg
|            |-accuracy_SVM.jpg
|            |- ...
|        |-Precision
|        |-Recall
|        |-F1_score
|    |-config	# 模型配置文件
|    |-logistic_regression.py
|    |-KNN.py
|    |- ...
|-CIFAR-10        #图像分类数据集
|    |- ...
|-IMDb            #英文情感分析数据集
|    |- ...
|-THUCNews        # 中文新闻分类数据集
|    |- ...
|
|-ref        # 参考
|-README.md
|- ...

```
~~~

## 分类性能指标详解
### 混淆矩阵基础

在讨论性能指标前，首先需要理解**混淆矩阵**（Confusion Matrix）。对于二分类问题，混淆矩阵定义如下：

$$
\begin{bmatrix}
TP & FP \\
FN & TN
\end{bmatrix}
$$

其中：
- **TP (True Positive)**: 真阳性，实际为正类，预测为正类 —— 预测为真，实际也为真
- **TN (True Negative)**: 真阴性，实际为负类，预测为负类 —— 预测为假，实际也为假
- **FP (False Positive)**: 假阳性，实际为负类，预测为正类 —— 预测为真，实际却为假的（Type I error）
- **FN (False Negative)**: 假阴性，实际为正类，预测为负类 —— 预测为假，实际却为真的（Type II error）

### 准确率 (Accuracy)

**准确率**衡量模型整体预测正确的比例，适用于类别平衡的数据集。

$$
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}
$$

**特点**：
- 直观易理解，范围在 $[0, 1]$ 之间，值越大越好
- **局限性**：在类别不平衡时可能具有欺骗性
- 例如：99%负样本，1%正样本，模型全预测为负，准确率可达99%，但完全无法识别正样本

### 精确率 (Precision)

**精确率**衡量模型预测为正类的样本中，有多少是真正的正类，关注**预测质量**。

$$
Precision = \frac{TP}{TP + FP}
$$

**应用场景**：
- 当**假阳性代价高**时更重要（如垃圾邮件过滤、医疗诊断）
- 例如：搜索引擎中，精确率高意味着返回的结果大多相关

### 召回率 (Recall)

**召回率**（也称敏感度、查全率）衡量实际为正类的样本中，有多少被正确识别，关注**覆盖程度**。

$$
Recall = \frac{TP}{TP + FN}
$$

**应用场景**：
- 当**假阴性代价高**时更重要（如疾病筛查、欺诈检测）
- 例如：癌症筛查中，召回率高意味着很少漏诊真正的患者

### F1 分数 (F1 Score)

**F1分数**是精确率和召回率的**调和平均数**，用于平衡两者，特别适用于类别不平衡的情况。

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall} = \frac{2 \times TP}{2 \times TP + FP + FN}
$$

**特点**：
- 范围在 $[0, 1]$ 之间，值越大越好
- 当精确率和召回率都很重要时，F1是综合评估的首选指标
- 调和平均数特性：对极端值更敏感，只有当两者都高时F1才高

### 多分类问题

对于多分类问题，可用以下指标进行计算：

#### 宏平均 (Macro-averaging)
对每个类别的指标单独计算，然后取算术平均：
$$
Precision_{macro} = \frac{1}{n} \sum_{i=1}^{n} Precision_i
$$

#### 微平均 (Micro-averaging)
先汇总所有类别的TP、FP、FN，再计算整体指标：
$$
Precision_{micro} = \frac{\sum_{i=1}^{n} TP_i}{\sum_{i=1}^{n} (TP_i + FP_i)}
$$



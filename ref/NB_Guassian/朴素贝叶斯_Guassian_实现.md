## 1. 贝叶斯定理基础

高斯朴素贝叶斯的核心是贝叶斯定理：

$$P(y|\mathbf{x}) = \frac{P(\mathbf{x}|y)P(y)}{P(\mathbf{x})}$$

其中：
- $P(y|\mathbf{x})$：后验概率，给定特征向量 $\mathbf{x}$ 时类别 $y$ 的概率
- $P(\mathbf{x}|y)$：似然，类别 $y$ 下特征向量 $\mathbf{x}$ 的概率
- $P(y)$：先验概率，类别 $y$ 的概率
- $P(\mathbf{x})$：证据，特征向量 $\mathbf{x}$ 的边际概率（在分类中可忽略，因为对所有类别相同）

## 2. 朴素贝叶斯的条件独立假设

**关键假设**：所有特征在给定类别条件下相互独立。

对于特征向量 $\mathbf{x} = (x_1, x_2, ..., x_n)$，有：

$$P(\mathbf{x}|y) = P(x_1, x_2, ..., x_n|y) = \prod_{i=1}^n P(x_i|y)$$

这个假设大大简化了计算，虽然在现实中特征往往相关，但在实践中效果通常不错。

## 3. 高斯分布假设

对于**连续型特征**，高斯朴素贝叶斯假设每个特征在给定类别下服从**高斯分布（正态分布）**：

$$P(x_i|y) = \frac{1}{\sqrt{2\pi\sigma_{y,i}^2}} \exp\left(-\frac{(x_i - \mu_{y,i})^2}{2\sigma_{y,i}^2}\right)$$

其中：
- $\mu_{y,i}$：类别 $y$ 下特征 $i$ 的均值
- $\sigma_{y,i}^2$：类别 $y$ 下特征 $i$ 的方差

## 4. 参数估计（训练阶段）

对于每个类别 $y$ 和每个特征 $i$，需要估计两个参数：

### 4.1 先验概率 $P(y)$

$$P(y) = \frac{\text{类别 } y \text{ 的样本数量}}{\text{总样本数量}} = \frac{N_y}{N}$$

### 4.2 高斯分布参数

对于类别 $y_c$ 的所有样本，计算特征 $i$ 的均值和方差：

**均值**：
$$\mu_{c,i} = \frac{1}{N_c} \sum_{j:y_j = c} x_{j,i}$$

**方差**（使用无偏估计，分母为 $N_c-1$）：
$$\sigma_{c,i}^2 = \frac{1}{N_c-1} \sum_{j:y_j = c} (x_{j,i} - \mu_{c,i})^2$$

其中 $N_c$ 是类别 $c$ 的样本数量。

## 5. 预测阶段

给定新样本 $\mathbf{x} = (x_1, x_2, ..., x_n)$，计算每个类别 $c$ 的后验概率（忽略常数 $P(\mathbf{x})$）：

$$P(c|\mathbf{x}) \propto P(c) \cdot \prod_{i=1}^n P(x_i|c)$$

由于直接计算乘积可能导致数值下溢，通常使用**对数概率**：

$$\log P(c|\mathbf{x}) = \log P(c) + \sum_{i=1}^n \log P(x_i|c) + \text{constant}$$

其中：
$$\log P(x_i|c) = -\frac{1}{2} \log(2\pi) - \frac{1}{2} \log(\sigma_{c,i}^2) - \frac{(x_i - \mu_{c,i})^2}{2\sigma_{c,i}^2}$$

**预测类别**：
$$\hat{y} = \arg\max_c \log P(c|\mathbf{x})$$

## 6. 针对Iris数据集的具体说明

对于Iris数据集前100个样本（2个类别：Setosa和Versicolor，4个特征）：

### 6.1 数据维度
- 类别数：$C = 2$ （0: Setosa, 1: Versicolor）
- 特征数：$n = 4$ （sepal length, sepal width, petal length, petal width）
- 样本数：$N = 100$

### 6.2 需要估计的参数
- 先验概率：$P(y=0)$, $P(y=1)$
- 每个类别每个特征的均值和方差：
  - Setosa类（$y=0$）：
    - $\mu_{0,1}, \mu_{0,2}, \mu_{0,3}, \mu_{0,4}$
    - $\sigma_{0,1}^2, \sigma_{0,2}^2, \sigma_{0,3}^2, \sigma_{0,4}^2$
  - Versicolor类（$y=1$）：
    - $\mu_{1,1}, \mu_{1,2}, \mu_{1,3}, \mu_{1,4}$
    - $\sigma_{1,1}^2, \sigma_{1,2}^2, \sigma_{1,3}^2, \sigma_{1,4}^2$

**总计需要估计的参数**：$2 + 2 \times 4 \times 2 = 18$ 个参数

### 6.3 避免零概率问题

在实际实现中，需要处理方差为零的情况。通常使用**方差平滑**：

$$\sigma_{c,i}^2 = \max(\sigma_{c,i}^2, \epsilon)$$

其中 $\epsilon$ 是一个很小的正数（如 $10^{-9}$）。

## 7. 完整算法流程

### 训练阶段：
1. **数据准备**：加载Iris数据集前100个样本，特征矩阵 $\mathbf{X} \in \mathbb{R}^{100 \times 4}$，标签向量 $\mathbf{y} \in \{0,1\}^{100}$
2. **按类别分组**：
   - $\mathbf{X}_0 = \{x_j | y_j = 0\}$ （Setosa类样本）
   - $\mathbf{X}_1 = \{x_j | y_j = 1\}$ （Versicolor类样本）
3. **计算先验概率**：
   - $P(y=0) = \frac{N_0}{100}$
   - $P(y=1) = \frac{N_1}{100}$
4. **计算高斯参数**：
   - 对每个类别 $c \in \{0,1\}$ 和每个特征 $i \in \{1,2,3,4\}$：
     - $\mu_{c,i} = \frac{1}{N_c} \sum_{j=1}^{N_c} x_{j,i}^{(c)}$
     - $\sigma_{c,i}^2 = \frac{1}{N_c-1} \sum_{j=1}^{N_c} (x_{j,i}^{(c)} - \mu_{c,i})^2$
     - $\sigma_{c,i}^2 = \max(\sigma_{c,i}^2, 10^{-9})$ （方差平滑）

### 预测阶段：
1. **输入**：新样本 $\mathbf{x} = (x_1, x_2, x_3, x_4)$
2. **对每个类别 $c \in \{0,1\}$ 计算得分**：
   $$\text{score}_c = \log P(c) + \sum_{i=1}^4 \left[ -\frac{1}{2} \log(2\pi) - \frac{1}{2} \log(\sigma_{c,i}^2) - \frac{(x_i - \mu_{c,i})^2}{2\sigma_{c,i}^2} \right]$$
3. **预测类别**：
   $$\hat{y} = \begin{cases} 
   0 & \text{if } \text{score}_0 > \text{score}_1 \\
   1 & \text{otherwise}
   \end{cases}$$

## 8. 数值稳定性优化

在实际代码实现中，可以进一步优化计算：

### 8.1 省略常数项
由于 $-\frac{1}{2} \log(2\pi)$ 是常数，可以省略：

$$\text{score}_c = \log P(c) - \frac{1}{2} \sum_{i=1}^4 \left[ \log(\sigma_{c,i}^2) + \frac{(x_i - \mu_{c,i})^2}{\sigma_{c,i}^2} \right]$$

### 8.2 矩阵形式表示
令 $\boldsymbol{\mu}_c = \begin{bmatrix} \mu_{c,1} \\ \mu_{c,2} \\ \mu_{c,3} \\ \mu_{c,4} \end{bmatrix}$，$\boldsymbol{\sigma}_c^2 = \begin{bmatrix} \sigma_{c,1}^2 \\ \sigma_{c,2}^2 \\ \sigma_{c,3}^2 \\ \sigma_{c,4}^2 \end{bmatrix}$

则得分可表示为：
$$\text{score}_c = \log P(c) - \frac{1}{2} \left[ \sum_{i=1}^4 \log(\sigma_{c,i}^2) + (\mathbf{x} - \boldsymbol{\mu}_c)^T \text{diag}(\boldsymbol{\sigma}_c^2)^{-1} (\mathbf{x} - \boldsymbol{\mu}_c) \right]$$

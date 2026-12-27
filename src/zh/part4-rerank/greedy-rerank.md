<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">约 32 分钟</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">中级</span>
</div>

# 基于贪心的重排

精排把五个候选排成 A、B、C、D、E。现在只能展示三个。A 和 B 已经放好，分数最低的 E 却拿到了第三个位置。阅读下面的例子时，留意选入 B 之后，**谁的分数掉得最多**。

## 4.1.0 一篇文章的分数和整张列表的效果

一篇讲树遍历的视频对你很有用。换个封面再放一次，还有那么有用吗？如果模型只给单条视频打分，就很难从分数中看出这种重复。

![左边的列表主题集中，右边的列表混入了其他主题。](../images/part4-homogenization.svg)

重排可以把“和前面的内容有多像”也算进去。下面用 MMR 每次挑一个候选，再用 DPP 看整组向量之间的关系。如果你的目标是连续看完一套课，先后顺序可能比主题差异更重要。

## 4.1.1 最大边际相关性重排（MMR）

**MMR（Maximal Marginal Relevance）** 的核心目标，是在保留高相关性物品的前提下，通过主动引入多样性来打破同质化。它的思想非常直白：每次挑选一个物品时，不仅看它 **自己有多相关** ，还要惩罚它 **与已选物品有多相似**。

### 边际收益公式

MMR 通过定义一个 **边际收益函数** 来量化物品 $i$ 对当前列表 $S$ 的增量价值：

$$MR(i) = \lambda \cdot \underbrace{\text{Rel}(i)}_{\text{相关性}} - (1-\lambda) \cdot \underbrace{\max_{j \in S} \text{Sim}(i,j)}_{\text{多样性惩罚项}}$$

其中各符号含义如下：

- $S$：已选物品集合
- $\text{Rel}(i)$：物品 $i$ 的相关性分数，直接继承精排模型输出（如 CTR 预估分）
- $\text{Sim}(i,j)$：物品 $i$ 与 $j$ 的相似度（0~1）
- $\lambda$：权衡参数（$0 \leq \lambda \leq 1$）

$\lambda$ 决定两项目标各占多少权重。

- $\lambda \to 1$：退化为纯精排序（只管相关性，不要多样性）
- $\lambda \to 0$：强制多样性优先（可能牺牲相关性）

![MMR 贪心挑选：每一步在「相关性」与「对已有列表的相似度惩罚」间取平衡](../images/part4-mmr-greedy.svg)

> MMR 的巧妙之处在于——它把「多样性」定义成了**对已经选过的东西的相似度惩罚**。物品越像已选项，边际收益越低。于是贪心过程天然地「避开了和它选过的东西撞车」的内容。

### 滑动窗口优化

当精排候选数量太多时，计算与 **所有** 已选物品的相似度会很昂贵。可以通过 **滑动窗口** 来对齐优化：相似度惩罚不再遍历整个 $S$，而只计算与最近选出的 $w$ 个物品（窗口 $W$）的相似度。

$$MR_{\text{win}}(i) = \lambda \cdot \text{Rel}(i) - (1-\lambda) \cdot \underbrace{\max_{j \in W} \text{Sim}(i,j)}_{\text{窗口多样性惩罚}}$$

其中 $W \subseteq S$ 是最近选择的 $w$ 个物品（$w = |W| \ll |S|$）。窗口法在长列表场景下大幅降低计算量，是工业落地的常用技巧。

### 手算案例：从 5 个物品中挑 top-3

假设候选集包含 5 个商品及其精排分（Rel），相似度矩阵如下（对角线为 1，表示自身相似度满分）：

| 商品 | Rel  | A   | B   | C   | D   | E   |
|------|------|-----|-----|-----|-----|-----|
| A    | 0.95 | 1.0 | 0.2 | 0.8 | 0.1 | 0.3 |
| B    | 0.90 | 0.2 | 1.0 | 0.1 | 0.7 | 0.4 |
| C    | 0.85 | 0.8 | 0.1 | 1.0 | 0.3 | 0.6 |
| D    | 0.80 | 0.1 | 0.7 | 0.3 | 1.0 | 0.5 |
| E    | 0.75 | 0.3 | 0.4 | 0.6 | 0.5 | 1.0 |

取 $\lambda=0.7$，走一遍贪心过程：

1. **初始选择** ：精排最高分 A（Rel=0.95），令 $S=\{A\}$。
2. **第二轮** （$S=\{A\}$）：
   - B: $0.7\times 0.90 - 0.3\times\max(\text{Sim}(A,B)=0.2) = 0.63 - 0.06 = 0.57$
   - C: $0.7\times 0.85 - 0.3\times 0.8 = 0.595 - 0.24 = 0.355$
   - D: $0.7\times 0.80 - 0.3\times 0.1 = 0.56 - 0.03 = 0.53$
   - E: $0.7\times 0.75 - 0.3\times 0.3 = 0.525 - 0.09 = 0.435$
   - 选 **B**（score=0.57），令 $S=\{A,B\}$。
3. **第三轮** （$S=\{A,B\}$）：
   - C: $0.7\times 0.85 - 0.3\times\max(\text{Sim}(A,C)=0.8,\ \text{Sim}(B,C)=0.1) = 0.595 - 0.24 = 0.355$
   - D: $0.7\times 0.80 - 0.3\times\max(0.1,\ 0.7) = 0.56 - 0.21 = 0.35$
   - E: $0.7\times 0.75 - 0.3\times\max(0.3,\ 0.4) = 0.525 - 0.12 = 0.405$
   - 选 **E**（score=0.405），令 $S=\{A,B,E\}$。

![B 加入之前，D 在剩余三项里领先。B 加入之后，D 的惩罚增大，E 升到第一。](../images/mmr-third-pick.svg)

**为什么第二轮领先 E 的 D 会落选？** D 与 A 的相似度只有 0.1，与刚入选的 B 却有 0.7。惩罚多了 `0.3 × (0.7 − 0.1) = 0.18`。E 的惩罚只多了 0.03。两者的相关性分数都没变，改变的是它们要搭配的那张列表。

最后得到 **[A, B, E]**。按表中三对相似度的平均值算，原来 [A, B, C] 是 `(0.2 + 0.8 + 0.1) / 3 ≈ 0.367`，现在是 `(0.2 + 0.3 + 0.4) / 3 = 0.300`。列表里重复的内容少了些，代价是用 0.75 分的 E 换下了 0.85 分的 C。

### 代码实现

```python
def MMR_Reranking(
    item_pool, k, lambda_param, sim_func, window_size=None
):
    """基于 MMR 的贪心重排，支持滑动窗口优化。"""
    candidates = list(item_pool)
    S = []
    if k <= 0 or not candidates:
        return S
    # 第一步：选取精排最高分物品
    if not 0 <= lambda_param <= 1 or (window_size is not None and window_size <= 0):
        raise ValueError("Invalid weight or window")
    first = max(candidates, key=lambda x: x.rel)   # ← KEY LINE: 首物品必选最相关
    S.append(first)
    candidates.remove(first)
    # 第二步：贪心迭代选择
    while len(S) < k and candidates:
        best_score, best_item = -float("inf"), None
        window = S[-window_size:] if window_size and len(S) > window_size else S
        for item in candidates:
            max_sim = max((sim_func(item, s) for s in window), default=0)
            # MMR 公式: lambda*Rel - (1-lambda)*max_sim
            score = lambda_param * item.rel - (1 - lambda_param) * max_sim  # ← KEY LINE
            if score > best_score:
                best_score, best_item = score, item
        if best_item is not None:
            S.append(best_item)
            candidates.remove(best_item)
        else:
            break
    return S
```

---

## 4.1.2 行列式点过程重排（DPP）

上一节我们看到，MMR 只计算候选与已选物品的 **两两** 相似度，贪心地避开与已选最相似的内容。这种方式 **无法捕捉多个物品间的复杂排斥关系** （例如三个相似物品叠加的冗余效应），而 **行列式** 恰恰能优雅地刻画这一点。

### 行列式如何度量多样性

假设我们通过余弦相似度计算物品间的相似度，每个物品有一个向量表示 $x_i$。对于待排序的所有物品 $X$，容易得到两两相似度矩阵 $S = X^T X$。

矩阵行列式的几何意义是：矩阵列向量张成的超立体的「有向体积」。在矩阵 $S$ 中，如果列向量 **线性相关** （在 2D 中两向量共线、在 3D 中三向量共面），向量「塌缩」到更低维空间，此时 $\det(S)=0$。反之，若线性 **不相关** ，向量张成的高维空间没有冗余。

> **行列式越大 ↔ 列向量越「正交」↔ 物品间越不相似 ↔ 多样性越高**；行列式越小 ↔ 向量越共线 ↔ 多样性越低。这正是用行列式度量多样性的几何直觉。

![行列式 = 张成的体积：向量越正交，体积越大，集合多样性越高](../images/part4-dpp-determinant.svg)

看一个具体例子。假设有 4 个物品：$a=$科幻动作片、$b=$科幻喜剧片、$c=$古装爱情片、$d=$古装悬疑片，其相似度矩阵为：

$$S = \begin{pmatrix} 1 & 0.9 & 0.1 & 0.2 \\ 0.9 & 1 & 0.1 & 0.1 \\ 0.1 & 0.1 & 1 & 0.8 \\ 0.2 & 0.1 & 0.8 & 1 \end{pmatrix}$$

比较子集 $\{a,b\}$（都是科幻）与 $\{b,d\}$（科幻 vs 古装悬疑）：

$$S_{a,b} = \begin{pmatrix} 1 & 0.9 \\ 0.9 & 1 \end{pmatrix}, \quad S_{b,d} = \begin{pmatrix} 1 & 0.1 \\ 0.1 & 1 \end{pmatrix}$$

它们的行列式分别为：

- $|S_{a,b}| = 1\times1 - 0.9\times0.9 = 0.19$
- $|S_{b,d}| = 1\times1 - 0.1\times0.1 = 0.99$

结果印证直觉：$\{b,d\}$ 跨类型、几乎正交，行列式大（0.99），多样性高；$\{a,b\}$ 同类型、高度共线，行列式小（0.19），多样性低。

### 相关性与多样性的融合：核矩阵

推荐中相关性与多样性是两个都要的指标。DPP 引入一个 **半正定核矩阵** $L$ 来同时优化二者。该矩阵可分解为 $L = B^T B$，其中 $B$ 的每一列是候选物品的表示向量。具体地，$B$ 的列由相关性得分 $r_i$（精排分）与归一化物品向量的乘积构成，因此核矩阵元素为：

$$\boldsymbol{L}_{ij} = \langle \boldsymbol{B}_i, \boldsymbol{B}_j \rangle = \langle r_i \boldsymbol{f}_i, r_j \boldsymbol{f}_j \rangle = r_i r_j \langle \boldsymbol{f}_i, \boldsymbol{f}_j \rangle$$

其中 $\langle \boldsymbol{f}_i, \boldsymbol{f}_j \rangle$ 即相似度得分 $S_{ij}$。于是核矩阵可写为：

$$\boldsymbol{L} = \text{Diag}(\boldsymbol{r}) \cdot \boldsymbol{S} \cdot \text{Diag}(\boldsymbol{r})$$

即对相似度矩阵的每一行、每一列分别乘上对应的相关性 $r_i$。

> 🧠 **Mental Model: 核矩阵是一张「双保险」打分表**
> 普通相似度矩阵 $S$ 只管「长相像不像」；核矩阵 $L$ 额外给每个物品乘上自己的相关性 $r_i$。于是：一个既**不相关（与已选差异大）**又**高相关（本身分高）**的物品，在 $L$ 里对应的「影响力」才最大。相关性像门票，多样性像座位布局——两者共同决定集合质量。

### 核矩阵构建示例

假设有 3 个物品，相似度矩阵 $S$ 与相关性向量 $r$：

$$S = \begin{bmatrix} 1 & 0.8 & 0.2 \\ 0.8 & 1 & 0.6 \\ 0.2 & 0.6 & 1 \end{bmatrix}, \quad r = \begin{bmatrix} 0.9 \\ 0.7 \\ 0.5 \end{bmatrix}, \quad \text{Diag}(r) = \begin{bmatrix} 0.9 & 0 & 0 \\ 0 & 0.7 & 0 \\ 0 & 0 & 0.5 \end{bmatrix}$$

计算 $L = \text{Diag}(r)\cdot S \cdot \text{Diag}(r)$：

$$L = \begin{bmatrix} 0.81 & 0.504 & 0.09 \\ 0.504 & 0.49 & 0.21 \\ 0.09 & 0.21 & 0.25 \end{bmatrix}$$

### 从行列式到「相关性 + 多样性」目标

对用户 $u$，被选中的候选集合为 $R_u$，核矩阵行列式表示集合质量：

$$|L_{R_u}| = \prod_{i \in R_u} r_{u,i}^2 \cdot |S|$$

两边取对数，得到：

$$\log |L_{R_u}| = \sum_{i \in R_u} \log r_{u,i}^2 + \log |S|$$

- 第一项只与「**相关性**」有关：$r_{u,i}^2$ 越大越相关；
- 第二项 $\log|S|$ 只与「**多样性**」有关：$S$ 越接近正交（余弦越接近 0），行列式越大。

因此 DPP 最终优化的目标，也化成了 **相关性项 + 多样性项** 的形式，并通过超参 $\theta$ 平衡二者权重：

$$\log |L_{R_u}| = \theta \sum_{i \in R_u} \log r_{u,i}^2 + (1-\theta) \log |S|$$

> 表面上看，DPP 的优化目标与 MMR 一样是「相关性 + 多样性的线性组合」。但**关键差异**在于：MMR 的多样性惩罚只看「与最相似已选项的两两相似度」（max 项），是**逐对的近似**；而 DPP 的 $\det(L)$ 通过行列式的体积语义，**一次性、联合地**刻画了整个子集内所有物品间的相互排斥关系，能精确表达三个甚至更多相似物品的叠加冗余。

### 贪心求解：Cholesky 加速

DPP 本质是一个概率模型，能把复杂的概率计算转换为简单的行列式计算。推断「使 $\log|L_{R_u}|$ 最大」的子集，是 **最大后验（MAP）推断**。Hulu 论文提出了一种改进的 **贪心算法** 快速求解：每次从候选集中贪心选一个使 **边际收益（Marginal Gain）** 最大的物品加入结果集 $Y_g$，直到满足停止条件：

$$j = \arg\max_{i \in Z \setminus Y_g} \log\det(\boldsymbol{L}_{Y_g \cup \{i\}}) - \log\det(\boldsymbol{L}_{Y_g})$$

由于 $L$ 半正定，可对其已选部分做 Cholesky 分解 $L_{Y_g} = V V^\top$。新物品 $i$ 加入后的核矩阵分块为：

$$\boldsymbol{L}_{Y_g \cup \{i\}} = \begin{bmatrix} \boldsymbol{L}_{Y_g} & \boldsymbol{L}_{Y_g,i} \\ \boldsymbol{L}_{i,Y_g} & \boldsymbol{L}_{ii} \end{bmatrix} = \begin{bmatrix} \boldsymbol{V} & \boldsymbol{0} \\ \boldsymbol{c}_i & d_i \end{bmatrix} \begin{bmatrix} \boldsymbol{V} & \boldsymbol{0} \\ \boldsymbol{c}_i & d_i \end{bmatrix}^\top$$

其中 $\boldsymbol{c}_i^\top = V^\top \boldsymbol{L}_{Y_g,i}$，$d_i = \sqrt{\boldsymbol{L}_{ii} - \|\boldsymbol{c}_i\|_2^2}$。利用分块下三角矩阵的行列式性质，可推导出：

$$\det(\boldsymbol{L}_{Y_g \cup \{i\}}) = \det(\boldsymbol{L}_{Y_g}) \cdot d_i^2$$

于是每次选择简化为：

$$j = \arg\max_{i \in Z \setminus Y_g} \log(d_i^2)$$

缓存每个候选的剩余增益，就能直接读取单个分数。要从 n 个分数中找最大值，仍得扫描一遍。

**算法流程：**
1. **初始化** ：$c_i = []$，$d_i^2 = L_{ii}$，$j = \arg\max_{i\in Z}\log(d_i^2)$，$Y_g = \{j\}$。
2. **迭代** ：当未达停止条件时，对每个 $i \in Z \setminus Y_g$：
   - $e_i = (L_{ji} - \langle c_j, c_i \rangle) / d_j$
   - $c_i = [c_i\ \ e_i]$，$d_i^2 = d_i^2 - e_i^2$
   - $j = \arg\max_{i\in Z\setminus Y_g}\log(d_i^2)$，更新 $Y_g = Y_g \cup \{j\}$
3. **返回** $Y_g$。

**代码实现：**

```python
import math
import numpy as np

def DPP_Reranking(item_pool, k, kernel_matrix, epsilon=1e-10):
    """基于 DPP 的贪心重排（Cholesky 加速）。"""
    n = len(item_pool)
    if n == 0 or k <= 0:
        return []
    k = min(n, k)
    kernel_matrix = np.asarray(kernel_matrix, dtype=float)
    if kernel_matrix.shape != (n, n) or epsilon <= 0:
        raise ValueError("Check kernel dimensions and epsilon")
    cis = np.zeros((k, n))          # 存储 c_i 向量
    di2s = np.copy(np.diag(kernel_matrix))  # 存储 d_i^2
    selected = []
    # 第一步：选 d_i^2 最大的物品（相关性最高者优先）
    j = int(np.argmax(di2s))        # ← KEY LINE: 初始选核矩阵对角最大者
    if di2s[j] < epsilon:
        return []
    selected.append(j)
    while len(selected) < k and len(selected) < n:
        k_cur = len(selected) - 1
        ci_opt = cis[:k_cur, j]
        di_opt = math.sqrt(di2s[j])
        elements = kernel_matrix[j, :]
        # e_i = (L_{ji} - <c_j, c_i>) / d_j
        eis = (elements - np.dot(ci_opt, cis[:k_cur, :])) / di_opt  # ← KEY LINE
        cis[k_cur, :] = eis
        di2s -= np.square(eis)      # 更新 d_i^2 = d_i^2 - e_i^2
        di2s[selected] = -np.inf
        j = int(np.argmax(di2s))    # 下一步选 log(d_i^2) 最大者
        if di2s[j] < epsilon:
            break
        selected.append(j)
    return [item_pool[idx] for idx in selected]

def create_kernel_matrix(item_pool, sim_func):
    """构建 DPP 核矩阵 L = diag(r) * S * diag(r)。"""
    n = len(item_pool)
    r = np.array([it.rel for it in item_pool])
    S = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i != j:
                S[i, j] = sim_func(item_pool[i], item_pool[j])
    if not np.isfinite(S).all() or not np.allclose(S, S.T, rtol=0, atol=1e-10):
        raise ValueError("Expected finite symmetric similarities")
    S = (S + S.T) / 2
    if n and np.linalg.eigvalsh(S)[0] < -1e-10:
        raise ValueError("Similarity matrix is not positive semidefinite")
    return r.reshape((n, 1)) * S * r.reshape((1, n))  # ← KEY LINE: 融合相关性与多样性
```

核矩阵应当对称、半正定，并与候选顺序一致。第 t 轮要对 n 个候选各做一个长度约为 t 的内积，取 k 项共需 $O(nk^2)$ 时间，另计建核的开销。若所有剩余方向都与已选项重合，程序会提前停止，返回不足 k 项。

这里对小矩阵做特征值检查，代价为 $O(n^3)$。大规模时可直接用特征向量的 Gram 矩阵。试判断两个单位对角的对称矩阵。二阶矩阵的非对角元为 −0.5，特征值为 0.5 和 1.5，可以用。三阶矩阵的上三角非对角元依次为 0.9、0.9、0，行列式为 $1-2(0.9)^2=-0.62$，不能用。

下面这个交互演示让你亲手观察：给定候选与相似度，MMR 与 DPP 如何一步步挑出列表，以及 $\lambda / \theta$ 如何影响结果。

两个单位向量组成的 Gram 矩阵，行列式为 $1-s^2$。若内积从 0 变为 0.9，行列式从 1 降为 0.19。试预测等质量时哪一对更多样。

<iframe title="用行列式比较候选组合的多样性" src="../viz/part4-dpp.html?embed&vizId=part4-dpp" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

拖动「权衡参数」滑块，点击「下一步」逐步观察贪心挑选过程，对比 MMR 的线性惩罚与 DPP 的行列式体积视角在最终列表上的差异。

---

## 4.1.3 MMR 与 DPP：启发式线性组合 vs 行列式框架

学完两种方法，我们用一张表把它们的本质区别钉死，避免「会背公式却说不清差异」。

![MMR 与 DPP 的范式对比：逐对近似惩罚 vs 集合级体积精确控制](../images/part4-mmr-vs-dpp.svg)

| 维度 | MMR（最大边际相关） | DPP（行列式点过程） |
|------|--------------------|--------------------|
| 多样性建模 | 与 **最相似已选项** 的两两相似度（`max` 惩罚） | 整个子集行列式的 **体积语义** （联合排斥） |
| 数学本质 | 启发式 **线性组合** ：$\lambda\cdot\text{Rel} - (1-\lambda)\cdot\max\text{Sim}$ | 行列式框架：$\det(L)$ 度量集合质量 |
| 高阶冗余 | **无法** 捕捉「三物品共线」式叠加冗余 | **能**精确刻画多物品间相互排斥 |
| 可调性 | 单旋钮 $\lambda$ 直观易懂 | 核矩阵 $L$ 构造灵活，超参 $\theta$ |
| 计算成本 | 极低（两两相似度） | 中（需核矩阵 + Cholesky 加速） |
| 适用场景 | 候选大、要求轻量可解释、快速上线 | 候选中等、对多样性质量要求高 |

> 两者的**目标形态相同**（相关性 + 多样性的权衡），但**实现哲学不同**：MMR 是「人写规则、贪心执行」的**启发式**；DPP 是「用行列式几何严格定义多样性」的**概率框架**。当你的多样性需求只是「别太重复」时，MMR 足够；当你要**精确控制集合级多样性**（如展览选品、信息流去重）时，DPP 更靠谱。

### 拼图 vs 装箱

> MMR 像「每次挑一块**和已拼部分差异最大**的拼图」——只看新块和现有边界的咬合，是个局部 heuristics。DPP 像「先量好整盒拼图能拼出的**总体积**再决定留哪几块」——它同时考量所有块之间的相互遮挡，是从集合整体出发的全局衡量。

---

## 4.1 容易出错的地方

| 序号 | 误区 | 例子 | 原因 | 改法 |
|---|---------|---------|---------------|-----|
| 1 | 把重排当排序的重复 | 「重排再算一遍 CTR 不就行了」 | 排序求单点精度，重排求列表级体验，目标不同 | 重排目标是相关性×多样性的帕累托最优 |
| 2 | $\lambda$ 设错方向 | 想要多样性却设 $\lambda=0.95$ | $\lambda\to1$ 退化为纯相关性，无多样性 | 要多样性就调低 $\lambda$（如 0.3~0.7） |
| 3 | 以为 MMR 能捕获高阶冗余 | 认为 MMR 已处理「三相似物品」 | MMR 只用 $\max\text{Sim}$，只看最相似的一个 | 高阶冗余交给 DPP 的行列式 |
| 4 | 混淆相似度要求 | 只检查元素范围 | 数值都在 [0,1] 仍可能有负特征值 | DPP 用对称半正定核，MMR 按相似度尺度调整惩罚权重 |
| 5 | DPP 核矩阵忘记乘相关性 | 只用相似度矩阵 $S$ 当 $L$ | 丢失相关性项，选出「很不同但不相关」的垃圾 | 必须 $L=\text{Diag}(r)S\text{Diag}(r)$ |

---

## 本章小结

### 概念速查

| 概念 | 要点 | 用途 |
|---------|-----------|----------------|
| 列表同质化 | 排序逐点最优→头部雷同，损害体验与生态 | 重排存在的根本动机 |
| MMR | $MR=\lambda\text{Rel}-(1-\lambda)\max\text{Sim}$，贪心挑选 | 最轻量、可解释的多样性重排 |
| 滑动窗口 | 只惩罚最近 $w$ 个已选项 | 长列表降成本，工业常用 |
| DPP 行列式 | $\det=$ 体积；越大越正交越多样 | 用几何严格度量集合多样性 |
| 核矩阵 | $L=\text{Diag}(r)S\text{Diag}(r)$ 融合相关性+多样性 | 把两目标统一进一个矩阵 |
| Cholesky 加速 | 选 $j=\arg\max\log(d_i^2)$ | 让 DPP 实时可行 |
| MMR vs DPP | 逐对近似 vs 集合级精确 | 决定方法选型 |

### 常见问题

**Q1: 重排必须放在排序之后吗？能不能只做重排？**
> 答　重排的输入是「已带相关性分数的候选列表」，所以它天然依赖排序（或召回）先产出候选。只做重排而跳过排序，等于在没有质量排序的池子里硬挑，效果有限。

**Q2: $\lambda=0.5$ 是不是「相关与多样各一半」的最优解？**
> 答　不一定。最优 $\lambda$ 取决于业务：内容社区可能偏多样性（更低 $\lambda$），电商搜推可能偏相关（更高 $\lambda$）。需用线上指标（多样性指标 + 留存/时长）反搜。

**Q3: DPP 的行列式一定比 MMR 结果好？**
> 答　在「需要精确集合级多样性」时 DPP 更优；但 MMR 更轻量、可解释、易调参。小候选、快速上线场景 MMR 往往性价比更高。没有绝对胜负，看约束。

### 前后关联

- **4.2** （个性化重排）跳出「人设目标函数」，用 PRM/PRS 让模型从数据端到端学列表最优。
- **3.x** （排序）提供 MMR/DPP 所需的精排相关性分数 $r_i$ 与候选。
- **Part 5 趋势** （去偏/冷启动）多样性重排是缓解「头部集中、长尾沉没」的直接手段。
- **生成式推荐（下篇）** 把重排融进端到端序列生成，MMR/DPP 的启发式目标被可学习目标替代。

---

## 动手练习

**练习 4.1.1 — 识别重排动机** 基础

某短视频 App 的精排输出前 5 条全部是「同一搞笑博主的同类段子」，用户刷完 2 条就划走。请指出这反映了重排环节要解决的哪类问题，并各举一条对应的代价。

<details>
<summary>查看解答</summary>

**思路** 用 4.1.0 的「同质化」框架归因。

- 反映的问题： **排序输出同质化**——精排逐点最优化导致头部内容高度相似。
- 两条代价：
  1. **用户体验恶化** ：审美疲劳、兴趣衰减，用户早早划走（对应题干「刷完 2 条就划走」）。
  2. **系统效率损失** ：长尾/其他博主内容曝光不足，生态多样性下降。

**要点**
- 重排存在的根本动机就是打破这种「相关但雷同」。
- 诊断时先分清是「精度不够」还是「体验单一」，后者才归重排管。

</details>

---

**练习 4.1.2 — 手算 MMR** 进阶

给定 4 个候选物品及其 Rel 与相似度矩阵（仅上三角需关注，对称）：

| 商品 | Rel | A | B | C | D |
|------|-----|---|---|---|---|
| A | 0.9 | 1.0 | 0.1 | 0.8 | 0.2 |
| B | 0.8 | 0.1 | 1.0 | 0.3 | 0.6 |
| C | 0.7 | 0.8 | 0.3 | 1.0 | 0.4 |
| D | 0.6 | 0.2 | 0.6 | 0.4 | 1.0 |

取 $\lambda=0.6$，用 MMR 贪心选出 top-3 列表（列出每轮各候选的 $MR$ 值与所选物品）。

<details>
<summary>查看解答</summary>

**思路** 套公式 $MR(i)=\lambda\text{Rel}(i)-(1-\lambda)\max_{j\in S}\text{Sim}(i,j)$，$1-\lambda=0.4$。

- **轮 1（S=∅，惩罚项=0）：** A: $0.6\times0.9=0.54$；B: $0.48$；C: $0.42$；D: $0.36$。选 **A**（0.54），S={A}。
- **轮 2（S={A}）：** B: $0.48-0.4\times0.1=0.44$；C: $0.42-0.4\times0.8=0.42-0.32=0.10$；D: $0.36-0.4\times0.2=0.28$。选 **B**（0.44），S={A,B}。
- **轮 3（S={A,B}）：** C: $0.42-0.4\times\max(0.8,0.3)=0.42-0.32=0.10$；D: $0.36-0.4\times\max(0.2,0.6)=0.36-0.24=0.12$。选 **D**（0.12）。

最终 top-3： **[A, B, D]**。注意 C 因与 A 高度相似（0.8）被大幅惩罚，体现了 MMR 的多样性避撞。

**要点**
- 每轮只需与「已选集合」算 max 相似度。
- 高相关但撞车的物品（C）会被压低，这正是多样性生效的标志。

</details>

---

**练习 4.1.3 — 核矩阵构建** 进阶

3 个物品相关性 $r=[0.9, 0.7, 0.5]^T$，相似度矩阵 $S=\begin{bmatrix}1&0.8&0.2\\0.8&1&0.6\\0.2&0.6&1\end{bmatrix}$。请写出 DPP 核矩阵 $L=\text{Diag}(r)S\text{Diag}(r)$ 的结果，并指出 $L_{2,3}$ 的值与含义。

<details>
<summary>查看解答</summary>

**思路** 逐元素 $L_{ij}=r_i r_j S_{ij}$。

$$
L = \begin{bmatrix}
0.9\\&0.7\\&&0.5
\end{bmatrix}
\begin{bmatrix}1&0.8&0.2\\0.8&1&0.6\\0.2&0.6&1\end{bmatrix}
\begin{bmatrix}0.9\\&0.7\\&&0.5\end{bmatrix}
= \begin{bmatrix}
0.81 & 0.504 & 0.09\\
0.504 & 0.49 & 0.21\\
0.09 & 0.21 & 0.25
\end{bmatrix}
$$

- $L_{2,3}=r_2 r_3 S_{23}=0.7\times0.5\times0.6=0.21$。
- 含义：物品 2 与物品 3 之间的「联合影响力」= 二者相关性之积 × 相似度，融合了相关性与多样性信息。

**要点**
- 对角 $L_{ii}=r_i^2$ 纯由相关性决定（初始选种依据）。
- 非对角同时编码「像不像」和「各自有多相关」。

</details>

---

**挑战题 · 设计一个选型论证** 挑战

某信息流产品有 200 个精排候选，要求重排延迟 < 20ms，业务方强调「绝不能出现连续 3 条同作者」。请写一段论证：应优先采用 MMR（可加「同作者惩罚」规则）还是 DPP？说明你的取舍与必要的工程改造。

<details>
<summary>提示</summary>

从延迟、可控性、多样性语义三方面权衡：200 候选 + <20ms 下 DPP 核矩阵与 Cholesky 仍可行但偏重；「禁连续 3 条同作者」是 **硬业务约束** ，MMR 易加规则（在相似度或惩罚项里注入作者维度的强惩罚），DPP 需把约束编码进核矩阵较麻烦。结论通常倾向 MMR + 业务规则，或 DPP 配合后处理约束。论证要点：可解释性、延迟、约束可表达性。

</details>

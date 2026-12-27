<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">约 25 分钟</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">方法</span>
</div>

# Word2Vec 专题附录

> 📝 **为何独立成篇：** [2.2 向量召回 (I2I)](../part2-retrieval/vector-recall-i2i.md) 的 2.2.1 只讲清了 Skip-Gram 的直觉与它在推荐里的迁移。本附录补全被略去的部分——**CBOW 架构、中心词/上下文双向量表的结构细节、负采样的精确数学形式、以及词向量运算（类比）性质**——让你在使用 Item2Vec / EGES / Airbnb 之前，先吃透底层引擎。

Word2Vec 的目标很朴素：用 **大量无标注文本** ，给每个词学一个 **低维稠密向量** ，使得：

- 语义相近的词，向量在空间中也相近；
- 词与词之间的关系可以通过 **向量运算** 反映出来。

这套表示可以直接喂给文本分类、机器翻译、信息检索等下游任务——而在推荐里，它被「结构同构」地迁移成了 Item2Vec。

---

## 1. 动机：从 one-hot 到稠密向量

早期最直接的做法是用 **one-hot 编码** 表示词：词表大小为 $V$，第 $i$ 个词就是一个第 $i$ 位为 1、其余为 0 的 $V$ 维向量。它直观，却有三个致命问题：

| 问题 | 说明 |
|------|------|
| 维度灾难 | $V$ 常达百万级，向量又高又稀疏 |
| 无法表达语义 | 任意两个不同词的 one-hot 内积都为 0，「猫」和「狗」被当成毫不相干 |
| 无法表达语法 | 单复数、时态等关系完全丢失 |

我们需要一种 **既低维、又能承载语义/语法信息** 的表示——这正是 Word2Vec 要解决的。

---

## 2. 分布假说与上下文窗口

Word2Vec 的理论根基是语言学的 **分布假说** （Firth, 1957）：

> *「You shall know a word by the company it keeps.」*
> 一个词的意义，由它常伴随出现的词决定。

![上下文窗口示意：中心词 loves 与滑动窗口 m=2 内的共现词](../images/word2vec-context.svg)

模型遍历语料中的每个词，通过调整词向量，使「预测的上下文」尽量逼近「语料中真实的上下文」。具体来说，若中心词 $w_t$ 在位置 $t$，其上下文为窗口 $m$ 内的词 $w_{t-m},\dots,w_{t-1},w_{t+1},\dots,w_{t+m}$。

---

## 3. 两种架构：Skip-gram 与 CBOW

Word2Vec 包含两个镜像对称的模型。在 [2.2.1](../part2-retrieval/vector-recall-i2i.md) 里我们只用了 Skip-Gram，这里把 CBOW 也补上。

![Skip-gram 与 CBOW 架构对比](../images/word2vec-arch.svg)

### 3.1 Skip-gram：用中心词预测上下文

给定一个中心词，模型预测其上下文词出现的概率。对窗口内上下文词 $w_{t+j}$，条件概率为

$$
P(w_{t+j}\mid w_t)=\frac{e^{\mathbf{v}_{w_{t+j}}^\top \mathbf{v}_{w_t}}}{\sum_{k=1}^{V}e^{\mathbf{v}_{w_k}^\top \mathbf{v}_{w_t}}}
$$

其中 $\mathbf{v}_{w_i}$ 是词 $w_i$ 的向量表示，$V$ 是词表大小。遍历整个语料，似然函数为

$$
\prod_{t=1}^{T}\prod_{-m\le j\le m,\;j\ne 0} P(w_{t+j}\mid w_t)
$$

### 3.2 CBOW：用上下文预测中心词

CBOW（Continuous Bag of Words）用整个上下文预测中心词。设 $C_t$ 是窗口中除中心位置外的位置集合，先对这些位置的输入向量取平均，再用输出表中的 $\mathbf u$ 计算各个候选词的得分。

$$
\mathbf h_t=\frac{1}{|C_t|}\sum_{i\in C_t}\mathbf v_{w_i},\qquad P(w_t\mid C_t)=\frac{\exp(\mathbf u_{w_t}^{\top}\mathbf h_t)}{\sum_{k=1}^{V}\exp(\mathbf u_k^{\top}\mathbf h_t)}
$$

> 比如窗口里只有「今天、喝、咖啡」三个词。Skip-gram 用「喝」分别预测「今天」和「咖啡」，CBOW 用两侧词的平均向量预测「喝」。前者为每一对词提供训练信号。交换左右词，基础版的两种模型都无法分辨先后。

---

## 4. 模型结构与双向量表

在 Skip-gram 中，同一个词可以做中心词，也可以做上下文词。为这两种角色各学一套参数，前面点积的两端就分别来自两张表。

![模型结构：中心词向量表 W 与上下文向量表 Wᶜ 分属两个空间](../images/word2vec-structure.svg)

以 Skip-gram 为例，设向量维度为 $D$，则存在 **两张** 向量表：

- 中心词向量表 $\mathbf{W}\in\mathbb{R}^{V\times D}$
- 上下文词向量表 $\mathbf{W}^c\in\mathbb{R}^{V\times D}$

前向计算流程：

1. 输入中心词的 one-hot 表示 $\mathbf{x}_t\in\{0,1\}^V$；
2. 查表得到中心词向量 $\mathbf{v}_{w_t}=\mathbf{x}_t^\top\mathbf{W}$；
3. 计算 $\mathbf W^c\mathbf v_{w_t}$，得到全部 $V$ 个候选词的分数。目标行由词 $w_{t+j}$ 的词表编号决定，$t+j$ 是它在句中的位置。
4. 经 Softmax 输出上下文词概率。

> **选哪张表做检索？**
> 跨表点积衡量中心词与上下文的匹配程度。要找用法相似的两个词，可以在训练后都查 $\mathbf W$，再算余弦相似度。也可以试用两表的平均向量，在验证集上比较检索效果。

---

## 5. 用负采样区分真实词对和噪声词对

**负采样（SGNS）** 用一个正项和 $k$ 个噪声项区分真实配对与噪声配对，输出不能直接当作全词表条件概率。Sampled Softmax 则用抽样近似归一化分类目标。

以 Skip-gram 为例，原目标被替换为：

$$
\log\sigma\!\left(\mathbf{v}_{w_{t+j}}^\top\mathbf{v}_{w_t}\right)
+\sum_{i=1}^{n_{\mathrm{neg}}}\mathbb{E}_{w_i\sim P_n(w)}\big[\log\sigma\!\left(-\mathbf{v}_{w_i}^\top\mathbf{v}_{w_t}\right)\big]
$$

其中 $\sigma(x)=\frac{1}{1+e^{-x}}$ 是 sigmoid，$n_{\mathrm{neg}}$ 为负样本数量，$P_n(w)$ 是负采样分布。原论文取

$$
P_n(w)=\frac{\mathrm{count}(w)^{3/4}}{\sum_{w'}\mathrm{count}(w')^{3/4}}
$$

> 比如观察到「喝、咖啡」，再抽到「车轮」和「海岸」。记三个配对的点积为 $s_+,s_1,s_2$。这次要最大化 $\log\sigma(s_+)+\log\sigma(-s_1)+\log\sigma(-s_2)$。第一项抬高真实词对的得分，后两项压低噪声词对的得分。三个 sigmoid 输出无需加起来等于 1。每个正对抽 $k$ 次时，计算点积的代价为 $O((k+1)D)$，完整 Softmax 则要 $O(VD)$。

> **抽样分布也会影响训练。**
> 相比按词频抽样，取 $3/4$ 次方会缩小高频词与低频词被抽中概率的差距。低频词有更多机会充当噪声样本，能否改善长尾召回还需用数据验证。

---

## 6. 词向量运算：类比性质

Word2Vec 最迷人的发现是：训练出的向量空间里， **语义关系可以用向量加减表达**。最经典的例子：

$$
\mathbf{v}_{\text{king}}-\mathbf{v}_{\text{man}}+\mathbf{v}_{\text{woman}}\approx\mathbf{v}_{\text{queen}}
$$

这意味着「王 − 男 + 女 ≈ 后」这种类比关系被编码进了几何结构。在推荐里，类似性质表现为「物品 A 与物品 B 的差别，约等于物品 C 与某物品 D 的差别」——这正是后续语义 ID、向量检索能做「可计算类比」的理论底气。

---

## 7. 从 Word2Vec 到推荐：Item2Vec 的桥接

把 Word2Vec 迁移到推荐，只需做一次 **结构同构替换** （详见 [2.2.1](../part2-retrieval/vector-recall-i2i.md)）：

| 文本世界 | 推荐世界 |
|----------|----------|
| 词语 | 物品 |
| 句子 | 用户交互序列 |
| 词语共现 | 物品被同一用户交互 |

替换后：

- Skip-gram + 负采样 → 直接成为 Item2Vec 的训练原型；
- 学到的物品向量 → 近邻检索即可实现 I2I 召回；
- EGES 把属性加入物品表示，Airbnb 还会按市场选取负样本。

> 先确定什么算共现。两件商品在同一个购物篮里和两件商品被连续浏览，提供的训练信号有何不同？

---

## 本章小结

- Word2Vec 用 **分布假说** 把「共现」学成「稠密语义向量」，解决了 one-hot 高维、稀疏、无语义的三大缺陷。
- **Skip-gram** 用中心词预测各个上下文词，**CBOW** 汇总上下文来预测中心词。
- Skip-gram 分别学习中心词表 $\mathbf W$ 和上下文表 $\mathbf W^c$。同类词检索可以直接使用中心词表。
- 每个正对对应 $k+1$ 个二元项。$P_n(w)\propto\mathrm{count}(w)^{3/4}$ 让低频词相对原词频更常被抽到。
- 词向量具备 **类比运算** 性质，为语义 ID 与向量检索提供理论支撑。
- 通过「词→物品、句子→行为序列」的同构替换，Word2Vec 直接成为 **Item2Vec** 与后续 I2I 方法的引擎。

### 前后关联

- **前置：** [2.2 向量召回 (I2I)](../part2-retrieval/vector-recall-i2i.md) 的 2.2.1 把本附录作为「序列建模理论基础」简要引用；读完本附录再回看，会更清楚 Item2Vec / EGES / Airbnb 为何那样设计。
- **后继：** [2.3 双塔模型 (U2I)](../part2-retrieval/two-tower.md) 用「用户塔 + 物品塔」的稠密向量做召回，与这里的「物品稠密向量」思路一脉相承；[6.4 Codebook 量化与语义 ID](../part6-gr-basic/codebook-quantization.md) 则是把「离散词 → 连续向量」反过来做成「连续向量 → 离散语义 ID」，可对照理解。

---

## 动手练习

<details>
<summary><b>Problem A.1 — 双向量表误区</b> 基础</summary>

有人把「咖啡」的中心词向量和「茶」的上下文向量取余弦，想找用法相似的饮品词。这个值能直接当作两词在中心词表中的相似度吗？

**思路** 回看第 4 节——$\mathbf{v}_{w_t}$ 来自 $\mathbf{W}$，$\mathbf{v}_{w_{t+j}}$ 来自 $\mathbf{W}^c$。

**答**　不能。两表列数相同，跨表余弦算得出来，但「茶」在两张表中的参数可以不同。要比较两个中心词，就从 $\mathbf W$ 取两行。预测「咖啡」附近是否会出现「茶」时，才用前者的中心向量与后者的上下文向量做点积。

</details>

<details>
<summary><b>Problem A.2 — 负采样缩放</b> 进阶</summary>

负采样分布用 $P_n(w)\propto \mathrm{count}(w)^{3/4}$ 而非直接用词频。若某词出现 16 次、另一词出现 81 次，分别计算它们在 $3/4$ 次方后的相对权重比（即 $81^{3/4}/16^{3/4}$），并说明这个设计对低频词的影响。

**思路** $16^{3/4}=(2^4)^{3/4}=2^3=8$；$81^{3/4}=(3^4)^{3/4}=3^3=27$。

**答：** 相对权重比 $=27/8\approx 3.375$。注意词频比是 $81/16\approx 5.06$，经过 $3/4$ 次方后差距被 **压缩** （5.06→3.375），等于 **上抬了低频词** 成为负样本的概率——让模型对罕见词也学到区分性向量，缓解长尾问题。

</details>

<details>
<summary><b>练习 A.3　从词对到物品对</b>　挑战</summary>

用户依次浏览 A、B、C。若只把左右相邻的物品视作上下文，A 能与谁组成正对？换成 [2.2.1](../part2-retrieval/vector-recall-i2i.md) 中的无序集合后呢？两者都用 SGNS，每个正对抽两个噪声样本，A 作中心时各有多少个二元项？

**思路**　先列出正对，再给每对配上噪声项。

**答**　相邻窗口只有 (A, B)，共 3 项。无序集合还包括 (A, C)，共 6 项。Item2Vec 用物品代替词，沿用了 SGNS 每个正对的二分类目标。构造正对的规则改变了，模型接收到的训练信号也会改变。

</details>

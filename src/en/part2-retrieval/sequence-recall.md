<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~35 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# Sequential Retrieval

> [Section 2.3](./two-tower.md) uses one user vector to retrieve candidates. Which items might a second query recover?

A reader regularly buys programming books and has just viewed three pairs of running shoes. The home page has ten slots. We want to retrieve both kinds of products and decide which interest matters more today.

[MIND](https://arxiv.org/abs/1904.08030) represents several interests and runs a query for each. [SDM](https://arxiv.org/abs/1909.00385) encodes the recent session and older behavior separately, then combines them with a gate. Both can use the item index structure from [Section 2.3](./two-tower.md). They differ in how they construct queries.

---

## 2.4.0 Why a Single Vector Isn't Enough: Breadth and Temporality of Interests

Suppose two interests point along $(1,0)$ and $(0,1)$. Their average is $(0.5,0.5)$. With candidates at those two vectors and at $(0.7,0.7)$, the third wins by dot product with a score of 0.7. Query each interest separately and the first two candidates each win once.

This example shows what averaging can hide. Next, see how MIND learns several directions from behavior and how SDM retains information about time.

![MIND: multi-interest capsules generated from behaviors via dynamic routing](../images/part2-sequence-mind.svg)

---

## 2.4.1 MIND: Capturing Diverse User Interests with Multiple Vectors

MIND (Multi-Interest Network with Dynamic Routing) borrows **capsule networks**' dynamic routing: soft-cluster historical behaviors by interest type, generating a dedicated interest vector per type. The core components are the **multi-interest extraction layer** and the **label-aware attention layer**.

### Multi-Interest Extraction (B2I Dynamic Routing)

Historical behaviors are treated as "behavior capsules" and multiple interests as "interest capsules"; dynamic routing groups related behaviors onto the corresponding interest dimension. MIND makes three modifications to the original dynamic routing:

1. **Shared transformation matrix** $S\in\mathbb{R}^{d\times d}$: all interest vectors live in the same representation space, easing subsequent similarity computation. Routing connection strength is $b_{ij} = u_j^T S e_i$ ($e_i$ behavior vector, $u_j$ interest capsule).
2. **Random initialization** of routing coefficients $b_{ij}$: prevents all interest capsules from converging to the same state (similar to K-Means random centroid initialization).
3. **Adaptive interest count** For an empty history use cold start. For history length n>0 this example uses $K'_u=\max(1,\min(K,\lfloor\log_2 n\rfloor))$, rounding down and clipping to the range 1 through K.

### The Four Routing Iteration Steps

1. **Compute routing weights**: Softmax over $b_{ij}$ gives the soft assignment of behavior $i$ to interest $j$:

$$w_{ij} = \frac{\exp{b_{ij}}}{\sum_{k=1}^{K_u'} \exp{b_{ik}}}$$

2. **Aggregate behaviors**: weight all behavior vectors (transformed by the shared matrix $S$) and sum, yielding a preliminary interest vector:

$$\boldsymbol{z}_j = \sum_{i\in \mathcal{I}_u} w_{ij} \boldsymbol{S} \boldsymbol{e}_i$$

3. **Nonlinear squashing.** A nonzero vector keeps its direction and gets a length in $[0,1)$, which can serve as a signal of interest strength. Map the zero vector directly to zero to avoid division by zero.

$$\boldsymbol{u}_j = \text{squash}(\boldsymbol{z}_j) = \frac{\lVert \boldsymbol{z}_j \rVert ^ 2}{1 + \lVert \boldsymbol{z}_j \rVert ^ 2} \frac{\boldsymbol{z}_j}{\lVert \boldsymbol{z}_j \rVert}$$

4. **Update routing coefficients**: update by the consistency (dot product) between the new capsule and behaviors:

$$b_{ij} \leftarrow b_{ij} + \boldsymbol{u}_j^T \boldsymbol{S} \boldsymbol{e}_i$$

The four steps repeat about 3 times, outputting the interest capsule set $\{u_j\}$.

### Spokespersons for Each Interest

> Suppose one group of actions concerns books and another concerns shoes. The two interest vectors retrieve two shortlists. If each contains five items and two items appear in both, the merged list has only eight distinct items. We need more candidates to fill ten slots.

### Label-Aware Attention

During training there is a "correct answer" (the item the user actually clicked next); use the target item's vector as the query to pick the most relevant of the multiple interests:

$$v_u = V_u \cdot \text{Softmax}(\text{pow}(V_u^T e_i, p))$$

The columns of $V_u$ are interest vectors and $e_i$ is the target item vector. Raise each dot product to power p before Softmax. With positive scores and a unique maximum above 1, that maximum eventually dominates. If all scores lie strictly between 0 and 1, all powers approach zero. For negative scores, specify valid exponents. Even powers can reverse the order. Training uses Sampled Softmax.

> Separate vectors can represent simultaneous interests. Their indices alone tell us little about which interest is more recent. To choose what to emphasize today, we need time information.

---

## 2.4.2 SDM: Fusing Long- and Short-Term Interests to Capture Dynamic Change

The core of SDM (Sequential Deep Matching) is to model the **short-term immediate interest** and the **long-term stable preference** separately, then fuse them intelligently.

### Capturing Short-Term Interest (Three-Layer Structure)

1. **LSTM** processes the current session sequence, learning temporal dependencies; its gating suppresses random misclicks:
$$\boldsymbol{h}_t^u = \boldsymbol{o}_t^u \tanh(\boldsymbol{c}_t^u),\quad \boldsymbol{X}^u=[\boldsymbol{h}_1^u,\ldots,\boldsymbol{h}_t^u]$$
2. **Multi-head self-attention** captures multiple interests within the sequence:
$$\text{head}_i^u = \text{Attention}(W_i^Q X^u, W_i^K X^u, W_i^V X^u)$$
$$\hat{X}^u = \text{MultiHead}(X^u) = W^O \text{concat}(\text{head}_1^u,\ldots,\text{head}_h^u)$$
3. **Personalized attention** uses the user profile $e_u$ as the query to weight the multi-head output:
$$\alpha_k = \frac{\exp(\hat{h}_k^{uT} e_u)}{\sum_{k=1}^t \exp(\hat{h}_k^{uT} e_u)},\quad \boldsymbol{s}_t^u = \sum_{k=1}^t \alpha_k \hat{h}_k^u$$

### Capturing Long-Term Interest (Feature-Dimension Aggregation)

Long-term behaviors are split into subsets by feature: item ID, leaf category, first-level category, shop, brand $\mathcal{L}^u=\{\mathcal{L}_f^u\mid f\in\mathcal{F}\}$. For each subset, attend with the user profile:

$$\alpha_k = \frac{\exp(g_k^{uT} e_u)}{\sum_k \exp(g_k^{uT} e_u)},\quad \boldsymbol{z}_f^u = \sum_k \alpha_k g_k^u$$

Concatenate the per-dimension representations and pass through a fully connected layer to get the long-term interest:

$$\boldsymbol{z}^u = \text{concat}(\{\boldsymbol{z}_f^u\}),\quad \boldsymbol{p}^u = \tanh(W^p \boldsymbol{z}^u + \boldsymbol{b})$$

### Fusing Long- and Short-Term Interest (Gating)

The gating network takes the user profile, short-term $\boldsymbol{s}_t^u$, and long-term $\boldsymbol{p}^u$, and outputs a 0~1 gating vector deciding per dimension the long/short contribution:

$$\boldsymbol{G}_t^u = \text{sigmoid}(W^1 e_u + W^2 \boldsymbol{s}_t^u + W^3 \boldsymbol{p}^u + \boldsymbol{b})$$

$$\boldsymbol{o}_t^u = (1-\boldsymbol{G}_t^u)\odot \boldsymbol{p}^u + \boldsymbol{G}_t^u \odot \boldsymbol{s}_t^u$$

![SDM: long- and short-term interests fused dynamically via gating](../images/part2-sequence-sdm.svg)

### Long-Term Taste vs. Current Mood

> Think of long-term interest as "your consistent taste" (loves sci-fi, prefers budget) and short-term interest as "your mood right now" (urgently buying running shoes). The gate is like a bartender: for different dimensions, pour more of the long term here, more of the short term there — neither a plain average nor one dominating the other, but **per-dimension dynamic blending**.

> SDM explicitly separates and fuses long/short term, modeling temporal dynamics more strongly than MIND; the cost is structural complexity (LSTM + multi-head + multi-feature-dimension attention + gating), with higher training and serving costs. Together with MIND it forms the two complementary routes of sequential retrieval: breadth vs. temporality.

---

## 2.4.3 Interactive Demo: Multi-Interest Vector Retrieval

The interactive demo below shows the MIND-style flow of "multiple interest vectors retrieve separately, then merge": the user's historical behaviors are clustered by dynamic routing into several interest capsules; each capsule retrieves its own Top-K from the item corpus; finally results are merged and deduplicated into retrieval candidates. Click "Next" to watch routing assign behaviors to different interests.

Fix three interests. If their lists are [A,B], [B,C] and [C,D], how many distinct items remain? The six positions cover four items.

<iframe title="Route five events to three interest capsules and merge candidates" src="../viz/part2-sequence-mind.html?embed&vizId=part2-sequence-mind" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

For each extra query, count how many distinct items it adds. Compare one and several vectors at the same final candidate count. Measure hit rate, distinct topics after deduplication and retrieval time. Hit rate alone cannot establish diversity.

---

## Common mistakes in 2.4

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Treating MIND capsules as independent models | "Each capsule trains separately" | Routing is shared and iterative, trained end-to-end jointly | Understand the soft-clustering nature of dynamic routing |
| 2 | Reading a norm as a measured probability | Claiming 0.9 means a 90% click rate | Range alone gives no calibration | Check predicted probabilities on held-out data |
| 3 | Naively concatenating long/short in SDM | "Concatenate and pass through a layer" | Loses information, hard to extract relevant parts | Use per-dimension dynamic gated fusion |
| 4 | Confusing MIND with multi-vector DSSM | "MIND is just several two-towers" | Routing soft-clusters, training uses label-aware attention | Distinguish "static multi-tower" from "dynamic routing" |
| 5 | Hard-coding the interest count K | Every user gets K=4 | Wastes compute on users with few behaviors | Use the adaptive $K_u'$ |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| MIND multi-interest | B2I dynamic routing + squash + label-aware | Multiple vectors express diverse interests, covering the long tail |
| SDM long-short fusion | LSTM+multi-head (short) / feature attention (long) / gating | Explicitly models interest temporal dynamics |
| Adaptive K | $K'_u=\max(1,\min(K,\lfloor\log_2 n\rfloor))$ | Nonempty histories only |
| Multi-vector retrieval | Each capsule retrieves separately, then merge | Complements single-vector two-tower |

### Common questions

**Q1: What is the most fundamental difference between MIND and two-tower?**
> A: Two-tower gives each user one vector (single-vector retrieval); MIND gives each user multiple interest vectors (retrieve separately per vector, then merge). The former easily averages away heterogeneous interests; the latter covers multiple interest threads simultaneously.

**Q2: Why does the squash function compress magnitude to [0,1)?**
> As the input norm grows, the output norm approaches one. Squashing preserves direction for nonzero inputs and limits the effect of length in later dot products. Length can express relative strength without being calibrated as a click probability.

**Q3: Is SDM's gate the same thing as LSTM's gates?**
> A: Same spirit (both use sigmoid gating) but different roles: LSTM gates control "information flow within the sequence"; SDM's gate controls "the per-dimension fusion ratio between long- and short-term interests".

### Connections to Later Chapters

- **2.5 (Streaming Index)** solves "diverse/long-tail interests" from another angle — preserving full history with cluster statistics, complementary to multi-vector retrieval.
- **3.x (Ranking)** sequence modeling (DIN/DIEN) on the ranking side further activates history with attention, echoing this chapter's retrieval.
- **2.3 (Two-Tower)** is the "single-vector baseline" of sequential retrieval; understanding it is prerequisite to appreciating multi-vector gains.

---

## Practice Problems

**Problem 2.4.1 — Adaptive Interest Count** 🟢 Easy

With K=4 and history lengths 32, 3, 1, 8 and 0, apply this section’s rounding rule to find the number of interest vectors.

<details>
<summary>Show solution</summary>

**Approach:** Substitute component by component.

User 1: $\log_2 32 = 5$, $\min(4,5)=4$, $\max(1,4)=4$ → $K_u'=4$.

For the rest, $\lfloor\log_2 3\rfloor=1$, length 1 clips up to 1, and length 8 gives 3. Length 0 skips routing and produces zero history vectors. Use the cold-start policy.

**Key points:**
- Active users cap at K; users with few behaviors automatically get fewer interests.
- Adaptivity avoids wasting multiple heads on sparse users.

</details>

---

**Problem 2.4.2 — squash Magnitude** 🟢 Easy

Given vector $\boldsymbol{z}=[3,4]$ (magnitude 5). Use the squash formula to compute $\boldsymbol{u}=\text{squash}(\boldsymbol{z})$, give the magnitude and direction, and explain what the magnitude means.

<details>
<summary>Show solution</summary>

**Approach:** Apply squash.

$$\lVert z\rVert=5,\quad \frac{\lVert z\rVert^2}{1+\lVert z\rVert^2}=\frac{25}{26}\approx0.962$$

$$\boldsymbol{u}=0.962 \cdot \frac{[3,4]}{5} = 0.962\cdot[0.6,0.8]=[0.577,0.769]$$

Magnitude ≈0.962, direction same as $[3,4]$ (i.e., $[0.6,0.8]$).

**Key points:**
- An input norm of 5 gives an output norm of $25/26\approx0.962$ by the squashing formula.
- Direction preserves the original attribute encoding; only the length is nonlinearly compressed.

</details>

---

**Problem 2.4.3 — Gated Fusion** 🟡 Medium

SDM gating: $\boldsymbol{o}_t=(1-G)\odot \boldsymbol{p}^u + G\odot \boldsymbol{s}_t^u$. Suppose a dimension has gate value $G=0.8$, long-term value $p=0.2$, and short-term value $s=0.9$. Compute the fused result for this dimension and interpret it.

<details>
<summary>Show solution</summary>

**Approach:** Substitute.

$$o = (1-0.8)\times0.2 + 0.8\times0.9 = 0.2\times0.2 + 0.72 = 0.04 + 0.72 = 0.76$$

**Answer:** The fused dimension is 0.76, close to the short-term value 0.9. Since $G=0.8$ leans short-term, on this dimension "current mood" matters more than "consistent taste" (e.g., the dimension corresponds to immediate category intent).

**Key points:**
- Gating is per-dimension; different dimensions can lean long or short.
- The ratio is decided jointly by the user profile + long/short vectors, not globally fixed.

</details>

---

**Problem 2.4.4 — Label-Aware Attention** 🔴 Hard

For scores $s=[0.9,0.3,0.1]$ and $p=1,10,100$, compute $w_j=e^{s_j^p}/\sum_k e^{s_k^p}$. Do the weights concentrate on the first interest?

<details>
<summary>Show solution</summary>

**Approach:** First compute $s^p$.

| p | $s^p$ | $\exp(s^p)$ | Z | Softmax |
|---|---|---|---:|---|
| 1 | 0.9, 0.3, 0.1 | 2.459603, 1.349859, 1.105171 | 4.914633 | 0.500465, 0.274661, 0.224874 |
| 10 | 0.348678, 0.000005905, $10^{-10}$ | 1.417193, 1.000006, 1.000000 | 3.417199 | 0.414724, 0.292639, 0.292637 |
| 100 | 0.00002656, ≈0, ≈0 | 1.000027, ≈1, ≈1 | 3.000027 | 0.333339, 0.333330, 0.333330 |

The last two powers are tiny, but their exponentials each contribute nearly 1 to the denominator. All three weights approach 1/3. A different rule, $\mathrm{Softmax}(ps)$, concentrates on this example’s unique maximum as the positive multiplier grows.

</details>

---

**🏆 Challenge: Designing a Combined Retrieval Setup**

A content platform needs both "coverage of the user's diverse interests" and "tracking the current session intent". In about 150 words, explain how to **combine** MIND (multi-interest) and SDM (long-short term) as a two-channel sequential retrieval setup: what each channel is responsible for, how results are merged and deduplicated, and which channel better fits recommending "content the user has never shown interest in but wants right now".

<details>
<summary>Hint</summary>

MIND's multi-interest capsules handle "breadth coverage" (programming/sports/food each retrieve separately); SDM's post-gating fused single vector handles "precision on current intent". Merge the two channels' Top-K, deduplicate by item, then truncate by similarity/diversity. SDM's short-term interest better fits "wants right now" immediate content, especially emerging in-session intent; MIND is better at awakening long-term diverse interests that were averaged away.

</details>

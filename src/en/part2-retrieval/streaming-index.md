<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~30 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Streaming Index Retrieval

> [Section 2.3](./two-tower.md) introduced item indexes, and [Section 2.4](./sequence-recall.md) represented several interests. Here we follow two kinds of updates, one from the reader and one from the catalog.

A listener often played classical music last year but has recently watched only variety shows. A new piano performance arrives today. To recommend it, the system needs evidence of that older interest and a searchable index containing the new video.

[Trinity](https://arxiv.org/abs/2402.02842) counts historical actions by cluster to surface interests that seldom appear in recent activity. [Streaming VQ](https://arxiv.org/abs/2501.08695) updates item assignments as training proceeds. These methods help distinguish a missing classical music cluster from a missing video within that cluster.

---

## 2.5.0 From Model Compression to Index Organization

Suppose the history contains 12 classical performances and 30 variety shows. Store two counts. After another show, they become 12 and 31. The last ten events might contain no music, but the counts still show the earlier interest. The two numbers cannot reconstruct the order of plays.

![Trinity: hierarchical clustering + statistical histogram retrieval](../images/part2-streaming-trinity.svg)

---

## 2.5.1 Trinity: Full-Interest Retrieval via Cluster Statistics

Trinity transfers "search-style interest modeling" to the retrieval stage, handling billions of candidates with a clustering-based statistical framework.

### The Interest Amnesia Problem

Online learning frameworks tend to fit recent samples. When training samples for some interest topic become sparse, the model's memory of that topic fades — Trinity calls this **Interest Amnesia**. Long-term behavior reveals the full picture of diverse interests (short-term is dominated by popular content); the diverse interests truly worth attention are **long-tail topics** not yet sufficiently pushed; and judging whether a user is truly interested in the long tail requires going back to long-term behavior to confirm. The three are interdependent.

### Building the Clustering System

The training stage uses **vector quantization (VQ)** to learn item cluster assignments. Maintain two levels of learnable cluster centroids: coarse primary clusters $\{\boldsymbol{e}_j^1\}_{j=1}^J$ ($J=128$) and fine-grained secondary clusters $\{\boldsymbol{e}_k^2\}_{k=1}^K$ ($K=1024$). Each item is assigned by nearest neighbor:

$$\hat{j} = \arg\min_j \lVert \boldsymbol{e}^1_j - \boldsymbol{x}\rVert^2,\quad \hat{k} = \arg\min_k \lVert \boldsymbol{e}^2_k - \boldsymbol{x}\rVert^2$$

The training loss jointly optimizes user–item and user–cluster matching:

$$L = \sum_p \sum_{\boldsymbol{A}\in\{\boldsymbol{x},\boldsymbol{e}^1_{\hat{j}},\boldsymbol{e}^2_{\hat{k}}\}} y_p\log\sigma(\boldsymbol{b}_p^T\boldsymbol{A}_p) + (1-y_p)\log(1-\sigma(\boldsymbol{b}_p^T\boldsymbol{A}_p))$$

An **exponential moving average (EMA)** moves cluster centers toward new batches of item vectors. Including older behavior gives items that rarely appear today a chance to influence training. Retention and sampling still affect the weight of each period.

### Ballot Boxes for Interests

> Treat each cluster as a ballot box. The 12 votes for classical music document past activity in the retained history. If we open only the box with the most votes, variety shows still win with 31. Giving music a chance requires a rule for choosing boxes.

### Histogram-Based Interest Retrieval

A behavior sequence of arbitrary length (up to 2500) is converted into a fixed-dimension statistical histogram: read each item's cluster ID, count behaviors per cluster, and obtain the primary cluster histogram $\boldsymbol{h}^1$ and secondary $\boldsymbol{h}^2$. Sorted by descending count, the interest distribution is clear at a glance. For example, sorted counts $[50,20,20,4,2,0,0,0]$ correspond to clusters $[10,33,100,91,62,21,5,83]$: cluster 10 is the dominant interest, 33/100 are diverse interests, 91/62 are exploratory interests.

Trinity accordingly designs three complementary retrievers:

1. **Diverse interest retrieval (Trinity-M)**: pick clusters with significant counts that may be ignored by the mainstream, at most one secondary cluster per primary cluster for dispersion — awakening "forgotten" topics.
2. **Long-tail interest retrieval (Trinity-LT)**: track cluster appearance intervals with streaming frequency estimation, $B[\mathcal{H}(c_k)]\leftarrow(1-\alpha)B[\mathcal{H}(c_k)]+\alpha(t-A[\mathcal{H}(c_k)])$; large intervals = long-tail topics; boost pushes when the user has significant counts in these long-tail clusters.
3. **Long-term interest retrieval (Trinity-L)**: use a lightweight two-tower to pick seed items from long-term behavior, then perform I2I retrieval based on Trinity embedding similarity.

### Comparison with Multi-Vector Methods

Multiple MIND vectors can retrieve the same popular items. Trinity counts activity by item cluster, making it easier to find clusters with past activity but few recent impressions. Since clusters are learned, inspect examples to see how closely each matches a recognizable topic.

When clusters change, check that the IDs in historical counts and the current index still refer to comparable content.

---

## 2.5.2 Streaming VQ: A Streaming Index Updated in Real Time

Even if retrieval selects classical music, yesterday’s index will miss today’s new video. Streaming VQ updates item assignments during training so an item can enter retrieval before the next full rebuild.

### The Core Mechanism of the Streaming Index

The training framework has two steps: the **index step** and the **ranking step**. The index step uses a two-tower to produce user/item embeddings, first optimized with an auxiliary task (in-batch contrastive learning) so that item vectors learn semantics independently of clustering:

$$L_{aux} = \sum_o -\log \frac{\exp(\boldsymbol{u}_o^T \boldsymbol{v}_o)}{\sum_r \exp(\boldsymbol{u}_o^T \boldsymbol{v}_r)}$$

Item embeddings are quantized to clusters by nearest neighbor:

$$k^*_o = \arg\min_k \lVert \boldsymbol{e}^k - \boldsymbol{v}_o\rVert^2,\quad \boldsymbol{e}_o = Q(\boldsymbol{v}_o)$$

The quantization centroids also participate in user–cluster matching optimization:

$$L_{ind} = \sum_o -\log \frac{\exp(\boldsymbol{u}_o^T \boldsymbol{e}_o)}{\sum_r \exp(\boldsymbol{u}_o^T \boldsymbol{e}_r)}$$

The item-to-cluster mapping is written to the parameter server in real time, centroids update via EMA, and the entire index updates live with training — no interrupted rebuilds.

### Index Repairability

Streaming updates bring degradation risk (no periodic rebuild to "reset"). The original VQ-VAE constrains distance with $L_{sim}=\sum_o\lVert\boldsymbol{v}_o-\boldsymbol{e}_o\rVert^2$, but in recommendation, data drift means cluster assignments should change dynamically — $L_{sim}$ actually gets in the way. Streaming VQ **replaces $L_{sim}$ with $L_{aux}$**: item embeddings update independently first, then $L_{ind}$ adjusts centroids to the new distribution — the "items first" principle keeps clusters adapting continuously instead of locking items into outdated clusters.

### Index Balance

Retrieval wants popular items spread evenly across clusters, so selecting a few clusters quickly narrows candidates. Streaming VQ promotes balance through multiple mechanisms:

- In $L_{ind}$'s softmax, popular items dominate samples; if they crowd into a few head clusters, centroids must represent many semantically diverse items with blurry representations and high loss; spreading across more clusters makes each centroid more consistent with lower loss — **the optimization itself favors balance**.
- EMA introduces popularity adjustment: $\boldsymbol{w}_k^{t+1}=\alpha\boldsymbol{w}_k^t+(1-\alpha)(\delta^t)^\beta\boldsymbol{v}_j^t$; niche items have larger gaps $\delta^t$, gaining larger weights when $\beta>0$, so centroids aren't dominated by popular items.
- Quantization introduces a perturbation $k^*_o=\arg\min_k \lVert\boldsymbol{e}^k-\boldsymbol{v}_o\rVert^2\cdot r,\; r=\min(\frac{c_k}{\sum c_{k'}/K}\cdot s,1)$; clusters with sample counts below $1/s$ of the mean get $r<1$, appearing "closer" and attracting items to join.

![Streaming VQ: two-tower + quantization index + real-time EMA updates](../images/part2-streaming-vq.svg)

### The Merge-Sort Serving Strategy

At serving time, the item embedding is decomposed into a personalization part and a popularity part:

$$\text{score} = \boldsymbol{u}^T\cdot Q(\boldsymbol{v}_{emb}) + v_{bias}$$

Items in one cluster share the personalized score $\boldsymbol u^T Q(v)$. Sort each list by decreasing popularity bias $v_{bias}$. Put the head of each nonempty list in a **max heap** keyed by the sum of both scores. After each pop, push the next item from that list. Stop at K distinct items or an empty heap.

> With scores 9 and 8 in one cluster and 7 in another, both winners come from the first cluster. Streaming VQ adapts the index at the cost of live mapping updates and EMA maintenance. Trinity uses histograms to preserve past interests.

---

## Common mistakes in 2.5

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Using only recent actions | Ten recent shows | Music plays fall outside the window | Inspect counts over a longer history |
| 2 | Constraining VQ with L_sim | Adding a similarity loss to Streaming VQ | Blocks dynamic changes of cluster assignments | Replace L_sim with L_aux |
| 3 | Ignoring temporal unbiasedness | Training Trinity with only recent behavior | Reproduces interest amnesia | Train with long-term sequences simultaneously |
| 4 | Popular items piling into head clusters | Not intervening on index balance | Blurry centroid representations, poor matching | Rely on L_ind + popularity adjustment |
| 5 | Confusing Trinity with MIND | "Both are multi-interest, so they're the same" | The former is index statistics; the latter is model multi-vectors | Distinguish the index route from the model route |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Interest amnesia | Online learning forgets sparse long-tail interests | Motivates organization outside the index |
| Trinity histogram | Count behavior by cluster | Examine older interests and select clusters |
| Streaming VQ | L_aux replaces L_sim + real-time EMA updates | Index adapts in real time, repairable |
| Heap merge | Personalized score + popularity bias | All lists compete on total score |

### Common questions

**Q1: Trinity and MIND both address "diverse interests" — what is the fundamental difference?**
> MIND learns several query vectors. Trinity counts actions in each cluster and uses those counts to select clusters. A nonzero count supplies evidence. Selection still depends on retrieval policy.

**Q2: Why does Streaming VQ use L_aux instead of L_sim?**
> A: L_sim locks items into old assignments "close to current centroids", blocking clusters from changing dynamically as data drifts; L_aux lets item vectors update independently first, then L_ind adjusts centroids — achieving "items-first" adaptation.

**Q3: What does merge sort do at serving time?**
> Each nonempty list competes. For a minimum of one item per source, assign duplicates to a single source by priority before reserving slots. Release quotas for empty lists. If K is smaller than the number of remaining sources, specify which sources take priority.

### Connections to Later Chapters

- **2.4 (Sequential Retrieval)** is the "multi-vector inside the model" route, complementary to this chapter's "statistics outside the index"; the two can be combined.
- **2.3 (Two-Tower)** the index step of Streaming VQ is exactly two-tower + quantization, carrying forward its vector outputs.
- **Part 3 (Ranking)** the candidates retrieved in this chapter proceed to the ranking stage for fine ranking.

---

## Practice Problems

**Problem 2.5.1 — Reading the Histogram** 🟢 Easy

Trinity converts a user's behavior sequence into a primary cluster histogram with descending counts $[50,20,20,4,2,0,0,0]$, corresponding to cluster indices $[10,33,100,91,62,21,5,83]$. Identify which clusters correspond to the dominant interest, diverse interests, and exploratory interests.

<details>
<summary>Show solution</summary>

**Approach:** Stratify by count.

- Dominant interest: highest count (50) → cluster **10**.
- Diverse interests: next highest, needing awakening (20,20) → clusters **33, 100**.
- Exploratory interests: lower counts (4,2) → clusters **91, 62**.
- The rest (21,5,83) have zero counts and can be ignored.

**Key points:**
- After descending sort, high counts = backbone, mid counts = diverse, low counts = exploratory.
- A nonzero count shows activity in the retained history. Selection depends on the cluster selection rule.

</details>

---

**Problem 2.5.2 — Quantization Assignment** 🟢 Easy

Streaming VQ quantization formula: $k^*_o=\arg\min_k\lVert\boldsymbol{e}^k-\boldsymbol{v}_o\rVert^2$. Given item $o$ with vector $\boldsymbol{v}_o=[1,0]$ and three cluster centroids $\boldsymbol{e}^1=[0,0]$, $\boldsymbol{e}^2=[1,1]$, $\boldsymbol{e}^3=[1,0]$. Find $k^*_o$.

<details>
<summary>Show solution</summary>

**Approach:** Compute squared distances to each centroid.

- $\lVert e^1-v_o\rVert^2 = \lVert[-1,0]\rVert^2 = 1$
- $\lVert e^2-v_o\rVert^2 = \lVert[0,1]\rVert^2 = 1$
- $\lVert e^3-v_o\rVert^2 = \lVert[0,0]\rVert^2 = 0$

The minimum is 0 → $k^*_o = 3$.

**Key points:**
- Quantization = nearest-neighbor assignment; items go to the closest centroid.
- In streaming updates, this mapping is written to the parameter server in real time.

</details>

---

**Problem 2.5.3 — The Interest Amnesia Intuition** 🟡 Medium

A user often listened to classical music but has watched only variety shows for three months. Explain how recent behavior might affect a two-tower query vector. Give an example where Trinity still counts music plays but the user receives no music recommendations.

<details>
<summary>Show solution</summary>

**Approach:** Compare how the two representations retain information.

**(a) Two towers.** A query built mainly from recent activity gives little weight to older music plays. Variety shows may occupy every top position.

**(b) Histogram.** With 12 music plays and 31 shows, choosing only the cluster with the highest count still leaves music out.

**Key points:**
- First check whether the topic is still represented in the history.
- Then check whether the retrieval policy selected it.

</details>

---

**Problem 2.5.4 — Merge-Sort Decomposition** 🔴 Hard

Streaming VQ serving score: $\text{score}=\boldsymbol{u}^T Q(\boldsymbol{v}_{emb})+v_{bias}$. Given the inner product of the user vector with an item's quantized vector as 0.6, and the item's popularity bias $v_{bias}=0.3$, compute the total score. Also explain: if two items have inner products 0.6 and 0.4 but $v_{bias}$ values 0.1 and 0.5, how does merge sort use these two terms at the "cluster level" and "within cluster" respectively.

<details>
<summary>Show solution</summary>

**Approach:** Substitute and explain the two-level ranking.

Total score $=0.6+0.3=0.9$.

Two items: A (inner product 0.6, bias 0.1) → 0.7; B (inner product 0.4, bias 0.5) → 0.9.

**Answer** The personalized term sets each cluster’s baseline. Bias orders items within it. If A and B head their lists, B wins 0.9 to 0.7. Compare A with the next item from B’s list.

**Key points:**
- The decomposition decouples "semantic grouping" from "popularity".
- Even round-robin can miss a source. Take one turn per list in order from A `[1,2]`, B `[1,3]`, C `[4,5]`. Skip duplicates without retrying that turn. The first three results are `[1,4,2]`, so B’s unique item 3 misses out.
- Now assign duplicates by priority A, B, C and reserve one slot per nonempty source in that order. Item 1 belongs to A. Three slots give `[1,3,4]`. Two slots give `[1,3]`, leaving C out. If B is empty and there are three slots, take `[1,4]` first and give the spare slot to the highest-scoring remaining item.

</details>

---

**🏆 Challenge: Combining Streaming Index Retrieval**

A short-video platform's trends churn every minute, with an enormous long tail and drifting user interests. In about 150 words, explain how to **combine** Trinity (histogram multi-retriever) and Streaming VQ (real-time quantization index) to build retrieval: what each compensates for, how the index is maintained in real time, and why this beats a pure two-tower for this scenario.

<details>
<summary>Hint</summary>

Use Trinity’s historical counts to identify clusters with few recent impressions and reserve candidate slots for them. Update item vectors and cluster assignments with Streaming VQ. If the two sets of clusters were trained separately, join on item IDs, since matching cluster numbers may refer to different topics. Deduplicate and monitor indexing delay, long-tail coverage and hit rate.

</details>

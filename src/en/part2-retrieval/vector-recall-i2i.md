<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~30 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Vector Retrieval (I2I)

A reader opens A, B, C, D and E in order. All five articles belong to one reading history. Which pairs should teach a model what goes with C?

## 2.2.0 What counts as a neighbour?

![With C in the middle, widening the radius from one to two adds two training pairs.](../images/item-context-pairs.svg)

At radius one, keep B and D, immediately beside C. Increase the radius to two and you also get A and E. Now move the centre to A, keeping radius two. There is nothing on the left, so the only pairs are (A, B) and (A, C).

Treat a session as a sentence and each item as a word. You can now use Skip-Gram to learn item vectors. The window defines what counts as a co-occurrence. To test next-click prediction, hold out later clicks. Including them in the query history would give the answer away.

**What about a book with no clicks?** Its ID has no training neighbours. Later in this section, EGES brings in attributes such as the author and category.

## 2.2.1 Word2Vec: The Theoretical Foundation of Sequence Modeling

> 📎 This section covers only the intuition of Skip-Gram and its transfer to recommendation. For the **CBOW architecture, structural details of the center-word/context-word two-way weight matrices $\mathbf{W}$/$\mathbf{W}^c$, the exact form of negative sampling, and word-vector analogy properties**, see **[Appendix: Word2Vec Deep Dive](../appendix/word2vec.md)**.

Word2Vec includes two architectures: **Skip-Gram** (predicting context from the center word) and **CBOW** (predicting the center word from context). Skip-Gram performs better in recommendation and is more widely adopted.

### The Skip-Gram Model

Given the center word $w_t$ at position $t$ of a sequence, the model maximizes the occurrence probability of all context words within its window (size $m$):

$$P(w_{t+j} | w_t) = \frac{e^{u_{w_{t+j}}^T v_{w_t}}}{\sum_{k=1}^{|V|} e^{u_{w_k}^T v_{w_t}}}$$

We use $v$ for centre vectors and $u$ for context vectors. A word can have a different vector in each role. The denominator sums the weights over vocabulary $V$.

If the three candidates have weights 6, 3 and 1 after exponentiation, the first has probability $6/(6+3+1)=0.6$. The denominator gets expensive as the vocabulary grows.

### The Guess-the-Neighbor Game

> Imagine playing "I say a word, you guess what's likely next to it". Hearing "king", you'd probably guess "queen" or "castle". Skip-Gram makes the model play this game: it doesn't ask "do these two words co-occur", but "given the center word, what words are most likely around it" — through repeated guessing, the model is forced to place semantically similar words at nearby positions in the vector space.

### Negative Sampling Optimization

Full Softmax is expensive. SGNS maximizes the following alternative objective.

$$\log \sigma(u_{w_{t+j}}^T v_{w_t}) + \sum_{i=1}^{n_{\mathrm{neg}}} \mathbb{E}_{w_i \sim P_n(w)} \log \sigma(-u_{w_i}^T v_{w_t})$$

**SGNS** uses one positive and $k$ noise terms to distinguish data pairs from noise pairs. Its scores do not give a normalized distribution over the vocabulary. Sampled Softmax uses sampling to approximate the normalized classification objective.

where $\sigma(x)=1/(1+e^{-x})$ and $n_{\mathrm{neg}}$ is the number of negative samples. The intuition: **raise** similarity for real word pairs, **lower** similarity for randomly sampled negative word pairs. This paradigm is exactly the technical cornerstone of subsequent recommender model training.

> Skip-Gram + negative sampling is efficient and scalable, the theoretical prototype for direct transfer to recommendation; but it works on "words", so user behavior sequences must be correctly mapped into training corpora before it applies to recommendation.

---

## 2.2.2 Build training pairs from clicks

Treat A, B, C, D and E as one basket. Pair each position with every other position in both directions and you get $5 \times 4=20$ pairs. Swapping B and E leaves the pairs unchanged.

Keep the click order and take only neighbours within one position. The five positions give 1, 2, 2, 2 and 1 pairs, a total of eight. After swapping B and E, C sits between E and D. Both approaches can train item vectors. They use different neighbours.

### Model implementation

Let $N(i)$ hold the context positions for position $i$. A basket uses every other position. A local window uses the other positions within its radius. Maximise the sum of log probabilities over positive pairs.

$$\mathcal{L} = \sum_{s \in \mathcal{S}}\sum_{i=1}^{|s|}\sum_{j\in N(i)}\log P(l_j \mid l_i)$$

To retrieve similar items, look up the seed vector and search for nearby candidate vectors.

![Word2Vec Skip-Gram and Item2Vec's sequence mapping](../images/part2-i2i-word2vec.svg)

> Item2Vec is extremely easy to implement (a few gensim calls), validating the feasibility of sequence modeling in recommendation; but it treats history as an unordered set, losing temporal order, and is powerless against **new-item cold start** — no interactions, no vector. These two points are exactly EGES's motivation.

---

## 2.2.3 EGES: Enhancing Sequences with Attribute Information

Item2Vec treats interaction history as an unordered set and cannot handle cold start. EGES (Enhanced Graph Embedding with Side information) addresses both with two innovations: **session-level graphs** better reflect behavior patterns, and **fusing side information** solves sparsity and cold start.

### Building the Item Relation Graph

EGES splits sessions by a "one-hour time window", building **directed edges** only between consecutive behaviors within the window, with edge weights as transition frequencies. Compared to treating the whole history as one sequence, this more accurately captures continuous interest transitions within specific periods. **Weighted random walks** on the graph generate training sequences, with transition probabilities determined by edge weights:

$$P(v_j|v_i) = \begin{cases} \frac{M_{ij}}{\sum_{j=1}^{|N_+(v_i)|}M_{ij}} & \text{if } v_j \in N_+(v_i) \\ 0 & \text{if } e_{ij} \notin E \end{cases}$$

### Fusing Side Information

Pure behavior sequences learn poorly for sparse items. GES first aggregates the item ID vector and attribute vectors with a simple average:

$$H_v=\frac{1}{n+1} \sum_{s=0}^n{W_v^s}$$

$W_v^s$ is the vector of the $s$-th attribute, and $W_v^0$ is the item ID vector. But averaging assumes all attributes are equally important, which clearly doesn't hold (phones hinge on brand, daily necessities on price).

**EGES's core innovation** is item-specific attention — learning a set of weights per item to emphasize the more important attributes:

$$H_v = \frac{\sum_{j=0}^n e^{a_v^j} W_v^j}{\sum_{j=0}^n e^{a_v^j}}$$

$a_v^j$ is a learnable weight. For **cold-start new items** with no behavior sequence and no trained $a_v^j$, EGES degrades to mean pooling over attribute vectors, directly obtaining a meaningful representation so the item can be included in I2I retrieval.

![EGES: item-specific attention aggregating multi-source vectors](../images/part2-i2i-eges.svg)

Training uses Word2Vec-style negative sampling, with the loss:

$$L(v,u,y) = -[y\log(\sigma(H_v^TZ_u)) + (1-y)\log(1-\sigma(H_v^TZ_u))]$$

> EGES significantly alleviates sparsity and cold start with side information, outperforming traditional methods on billion-scale data; the cost is maintaining an attention parameter matrix of $|V|\times(n+1)$, raising engineering and storage costs. It represents the "balancing behavior and content" school of industrial I2I retrieval.

---

## 2.2.4 Airbnb: Baking Business Objectives into the Sequence

As a short-term rental platform, Airbnb has non-standard listings, bookings sparser than clicks, critical geography, and a stronger need to drive **final booking conversion** rather than mere similarity. It redefined the "sequence".

### Business-Oriented Sequence Construction

- **Session segmentation**: a new session starts when the gap between user clicks exceeds 30 minutes, more accurately capturing coherent intent within a specific search context.
- **Differentiated behavior weights**: the final booking carries a much stronger preference signal than a plain click, and should receive higher weight in training.

### The Global Context Mechanism

Traditional Skip-Gram only looks at local context within the sliding window. Airbnb forms positive pairs between **the user's finally booked listing $l_b$** and every browsed listing in the sequence, no matter how far apart:

$$\underset{\theta}{\arg\max} \sum_{(l,c) \in \mathcal{D}_p} \log \frac{1}{1 + e^{-v_c^T v_l}} + \sum_{(l,c) \in \mathcal{D}_n} \log \frac{1}{1 + e^{v_c^T v_l}} + \log \frac{1}{1 + e^{-v_{l_b}^T v_l}}$$

The first two terms are standard Skip-Gram (positive/negative samples); the third term $\log\frac{1}{1+e^{-v_{l_b}^T v_l}}$ is the innovation — the booked listing provides an extra learning signal for every listing in the sequence, letting the model capture "what kinds of listing combinations ultimately lead to a booking".

![Airbnb: the booked listing as global context](../images/part2-i2i-airbnb.svg)

### Market-Aware Negative Sampling

Users typically only book within the same market (city/region). If negative samples come from other regions, the model easily learns the easy "geographic location" feature while ignoring differences between the listings themselves. Airbnb draws some negative samples from the **same market**:

$$\sum_{(l, l_m^-) \in \mathcal{D_m}} \log \frac{1}{1 + e^{v_{l_m^-}^T v_l}}$$

This forces the model to learn fine-grained differences between listings within the same region, improving discrimination.

> Airbnb writes "business conversion" and "geographic constraints" directly into the training objective, a model example of "business-objective-driven sequence construction"; but it is highly domain-customized (session thresholds and market partitions need business-specific tuning), less general than EGES.

---

## Common mistakes in 2.2

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Treating Item2Vec as an ordered sequence | Strictly sorting training data by timestamp | The Item2Vec paper treats history as an unordered set, losing temporal order | If order matters, use EGES/Airbnb/sequential retrieval (2.4) |
| 2 | Putting cold-start items directly into Item2Vec | New products have no vectors and can't be retrieved | No behavior means no co-occurrence, no learned vector | Use EGES's side-info mean pooling |
| 3 | Confusing SGNS with full Softmax | Reading each sigmoid as an item choice probability | The outputs need not sum to one | Use SGNS to distinguish observed pairs from noise. For normalized classification, consider Softmax or a sampled approximation. |
| 4 | Applying Airbnb to non-geographic scenarios | Forcing market-based negative sampling on general e-commerce | Without geographic constraints it introduces noise instead | Business customization needs matching domain signals |
| 5 | Averaging attribute aggregation | Using simple averaging à la GES | Assumes all attributes are equally important, which doesn't hold | Use item-specific attention weighting |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Word2Vec Skip-gram | Predict neighbors from a center word. SGNS uses $k+1$ binary terms per observed pair. | Train item vectors by replacing word pairs with item pairs. |
| Item2Vec | User sequence = sentence, item = word | Validates the feasibility of I2I vector retrieval |
| EGES | Item-specific attention $H_v=\sum e^{a^j}W^j/\sum e^{a^j}$ | Fuses side info to solve cold start/sparsity |
| Airbnb | Global context + market-aware negative sampling | Writes booking conversion/geography into the objective |

### Common questions

**Q1: What is the essential difference between Item2Vec and Word2Vec?**
> A: The architecture and objective function are identical; the only difference is the corpus — Item2Vec treats user interaction history as "sentences" and item IDs as "words", and by default treats history as an unordered set (losing temporal order). Word2Vec processes real text sequences.

**Q2: Are EGES's attention weights the same thing as Transformer attention?**
> A: Not exactly. EGES's attention is a weighted aggregation across multiple attribute sources of the same item (static, per-item), used to obtain a single item vector; Transformer attention is dynamic interaction between tokens within a sequence. Both are called attention, but they operate at different levels.

**Q3: Why does Airbnb add global context instead of relying only on the sliding window?**
> A: The sliding window only sees local neighbors, missing the strongest positive signal — the final booking (which may be far from the browsed listings). Global context pairs the booked listing with every browsed listing, reinforcing the learning of "what combination leads to conversion".

### Connections to Later Chapters

- **2.3 (Two-Tower Model)** uses deep networks to encode user/item vectors, upgrading I2I's "item vectors" to "user-item joint vectors" for U2I retrieval.
- **2.4 (Sequential Retrieval)** explicitly models temporal order (LSTM/capsules), fixing Item2Vec's loss of order.
- **2.5 (Streaming Index)** organizes massive vector indexes with clustering and streaming VQ, carrying forward the item vectors learned in this chapter.

---

## Practice Problems

**Problem 2.2.1 — Negative Sampling Intuition** 🟢 Easy

The Softmax denominator of Skip-Gram requires traversing the entire vocabulary $|V|$. In recommendation, the item corpus can reach hundreds of millions. In one sentence, explain what problem negative sampling solves, and what form of task it converts the original objective into.

For k=2, expand the three log terms for one draw.

<details>
<summary>Show solution</summary>

**Answer** Let $s_+$ score the positive pair and $s_1,s_2$ the noise pairs. Maximize $\log\sigma(s_+)+\log\sigma(-s_1)+\log\sigma(-s_2)$. The first term rewards high positive scores. The last two penalize high noise scores. Computing $k+1$ binary terms with d-dimensional dot products costs $O((k+1)d)$ versus $O(|V|d)$ for the full vocabulary.

</details>

---

**Problem 2.2.2 — The Item2Vec Mapping** 🟢 Easy

Map the following text-world concepts to the recommendation world: (a) word (b) sentence (c) word co-occurrence. Also explain how Item2Vec is used for I2I retrieval after training.

<details>
<summary>Show solution</summary>

**Approach:** Directly apply this chapter's mapping table.

- (a) word → **item**
- (b) sentence → **user interaction sequence**
- (c) word co-occurrence → **items interacted with by the same user**

**Retrieval usage:** After training, every item has a dense vector; take the nearest neighbors of a target item's vector (e.g., via ANN) to get the similar-item set as I2I candidates.

**Key points:**
- Structural isomorphism is Item2Vec's entire premise.
- Retrieval = nearest-neighbor search; no explicit co-occurrence matrix is needed.

</details>

---

**Problem 2.2.3 — EGES Attention** 🟡 Medium

EGES gives item $v$ a total of $n+1$ vectors ($n$ attributes plus ID), with attention weights $a_v^j$. Write the formula for the final vector $H_v$, and explain: if a phone's "brand" weight is far higher than its "price" weight, what would mean pooling (GES) lose?

<details>
<summary>Show solution</summary>

**Approach:** Write the weighted aggregation formula and compare with averaging.

$$H_v = \frac{\sum_{j=0}^n e^{a_v^j} W_v^j}{\sum_{j=0}^n e^{a_v^j}}$$

**Answer:** Mean pooling (GES) weights all attributes equally: $H_v=\frac{1}{n+1}\sum_{s=0}^n W_v^s$. If "brand" actually matters far more than "price" for phones, equal-weight averaging dilutes the key brand signal into a pile of weakly relevant attributes, yielding a more "mediocre" vector with reduced discrimination. EGES lets important attributes dominate via $e^{a^j}$ weighting, giving a sharper representation.

**Key points:**
- Attention is per-item; different items get different weight distributions.
- Equal-weight averaging assumes "attributes are equally important", which usually doesn't hold.

</details>

---

**Problem 2.2.4 — Airbnb Global Context** 🔴 Hard

In the third term of Airbnb's objective, $\log\frac{1}{1+e^{-v_{l_b}^T v_l}}$, $l_b$ is the booked listing and $l$ is some browsed listing in the sequence. Explain: when $v_{l_b}^T v_l$ is large (semantically close), how does this term's contribution to the loss change? How does this help the model learn "combinations that lead to bookings"?

<details>
<summary>Show solution</summary>

**Approach:** Analyze the behavior of sigmoid and the log term.

$\sigma(x)=1/(1+e^{-x})$: when $x=v_{l_b}^Tv_l$ is large, $\sigma(x)\to1$ and $\log\sigma(x)\to0$ (loss near 0, already learned); when $x$ is small/negative, $\sigma(x)\to0$ and $\log\sigma(x)\to-\infty$ (strong penalty). So the third term **maximizes** $v_{l_b}^T v_l$, i.e., pulls the booked listing's and browsed listings' vectors together.

**Answer:** This term pulls every browsed listing's vector toward its booked listing. After training, browsed listings that frequently co-occur with a booked listing get pushed closer — the model thus learns the pattern "this kind of browsed combination ultimately leads to this kind of booking", and at retrieval time is more likely to surface listings that truly drive conversion.

**Key points:**
- Global context breaks the sliding window's local restriction.
- It is essentially giving the strongest positive signal — "booking" — a global weight.

</details>

---

**🏆 Challenge: Design a Cold-Start I2I Solution**

A platform adds 100,000 new products daily, 80% of which receive fewer than 5 interactions in their first week. Write about 150 words explaining how you would use this chapter's methods (any combination of Item2Vec / EGES / Airbnb) to build an I2I retrieval pipeline where new products can be retrieved despite minimal interactions, and identify what kind of data must be paired with it.

<details>
<summary>Hint</summary>

New products have no behavior → Item2Vec is unusable; go the EGES route, using product attributes (category/brand/price/title vectors) with mean pooling to get cold-start vectors, then gradually refine them via random walks with "a few early interactions"; the platform must maintain a product side-info repository and a real-time behavior stream. See 2.5's streaming index for keeping vectors updated in real time.

</details>

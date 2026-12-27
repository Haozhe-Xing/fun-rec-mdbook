<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~35 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# Two-Tower Model (U2I)

> [Section 2.1](./collaborative-filtering.md) represents users and items as vectors. [Section 2.2](./vector-recall-i2i.md) finds neighbors of a particular item. Here we build a single query from several articles a reader has opened.

Suppose the reader’s vector is $(1,2)$ and the article vectors are $(2,0)$ and $(0,2)$. Multiply matching coordinates and add the products. The articles score 2 and 4, so the second article ranks first by dot product.

Computing those vectors takes work. Article titles and topics rarely change during the day, but the reader may have just finished another article. A **two-tower model** lets us compute article vectors ahead of time and update the reader vector on request. We’ll separate the two sides of a factorization machine (FM) score, then see how DSSM and YouTube learn their vectors.

---

## 2.3.0 Why Two Towers: From I2I to U2I

I2I can start with the article currently on screen. U2I can combine recent reading history with topics the reader selected. A new user ID alone tells us little, so keep a fallback such as popular articles or an editor’s selection for readers with no history or stated preferences.

![Two-tower model: user tower and item tower encode separately, then inner-product retrieval](../images/part2-two-tower-architecture.svg)

The encoders compute their vectors separately. During training, scores for positive and negative examples contribute to a shared loss, and both encoders receive gradients. When the item encoder is independent of the current user, many readers can share the same item vectors.

![The two encoders share a training objective. At serving time one live user vector searches an index of precomputed item vectors.](../images/part2-two-tower-lifecycle.svg)

At serving time we can score every item in a small catalog. In a large catalog, an approximate nearest neighbor (ANN) index can reduce the number of comparisons. Update the item vectors when switching models. The new user tower may assign different meanings to the coordinates in the old index.

---

## 2.3.1 FM (Factorization Machines): The Prototype of Two-Tower Models

Take two features, “reader selected math” and “article covers geometry.” A second-order FM learns a weight for each feature and an interaction coefficient for the pair. Its score combines a bias, a linear term and interactions between distinct pairs of features.

$$\hat{y}(\boldsymbol{x}) = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n}\sum_{j=i+1}^{n}\langle\boldsymbol{v}_i, \boldsymbol{v}_j\rangle x_i x_j$$

Each feature $i$ corresponds to a $k$-dimensional latent vector $\boldsymbol{v}_i$, with interactions modeled through the inner product $\langle\boldsymbol{v}_i,\boldsymbol{v}_j\rangle=\sum_{f=1}^k v_{i,f}v_{j,f}$.

### Computational Complexity Simplification

With $n$ features, a direct calculation takes $n(n-1)/2$ dot products. Expanding a square gives another way to compute the interaction term.

$$\sum_{i=1}^{n}\sum_{j=i+1}^{n}\langle\boldsymbol{v}_i, \boldsymbol{v}_j\rangle x_i x_j = \frac{1}{2}\sum_{f=1}^{k}\left(\left(\sum_{i=1}^{n}v_{i,f}x_i\right)^2 - \sum_{i=1}^{n}v_{i,f}^2 x_i^2\right)$$

Complexity drops from $O(kn^2)$ to $O(kn)$, letting FM handle large-scale sparse data.

### Latent Vectors as Building Blocks

> In one latent dimension, suppose the three contributions $v_{i,f}x_i$ are 1, 2 and 3. Summing pairwise products gives $2+3+6=11$. Alternatively, take $(1+2+3)^2=36$, subtract $1^2+2^2+3^2=14$ and divide by two. Each distinct pair appears twice in the expanded square.

### Decomposition into a Two-Tower Structure

Split the features into user features $U$ and item features $I$, each computed from its own side alone. For a fixed request, the bias, user linear terms and user–user interactions are constant across items. For ranking purposes we can drop these constants and use the following retrieval score.

$$\text{score}_{FM} = \sum_{t\in I} w_t x_t + \frac{1}{2}\sum_{f=1}^{k}\left(\left(\sum_{t\in I}v_{t,f}x_t\right)^2 - \sum_{t\in I}v_{t,f}^2x_t^2\right) + \sum_{f=1}^{k}\left(\sum_{u\in U}v_{u,f}x_u\sum_{t\in I}v_{t,f}x_t\right)$$

The last term is a dot product of two vector sums. Put the first two terms together in the first coordinate of the item vector and put 1 in the matching user coordinate. Both $V_{item}$ and $V_{user}$ are column vectors. The semicolon denotes vertical concatenation.

$$\text{score}_{FM} = V_{item}^{T} V_{user}$$

- User vector: $V_{user} = [1; \sum_{u\in U} v_u x_u]$
- Item vector: $V_{item} = [\sum_t w_t x_t + \frac{1}{2}\sum_f((\sum_t v_{t,f}x_t)^2 - \sum_t v_{t,f}^2x_t^2); \sum_t v_t x_t]$

![FM second-order interactions reorganized as a two-tower inner product](../images/part2-two-tower-fm.svg)

> The products $x_i x_j$ make the score quadratic in the inputs. The decomposition relies on separating features by side. A feature like “how many times this reader has read this author” would require both the reader and the article.

---

## 2.3.2 DSSM: Deep Structured Semantic Model

[Huang et al. introduced DSSM](https://posenhuang.github.io/papers/cikm2013_DSSM_fullversion.pdf) for web search. They mapped queries and documents into a shared space, compared them by cosine similarity and learned from clicks. For recommendation we can use a reader profile as the query and a candidate article as the document.

### The Two-Tower Architecture in Recommendation

The user tower encodes reading history and preferences. The item tower encodes the article ID, topic and other attributes. Each tower can combine features through several network layers. For a dot product, their output vectors need the same number of dimensions.

### The Multi-Class Training Paradigm

Given a request $x$ and a candidate set $M$, we train the model to increase the probability of the clicked article $y$ among those candidates.

$$P(y|x,\theta) = \frac{e^{s(x,y)}}{\sum_{j\in M}e^{s(x,y_j)}}$$

$M$ can contain the full catalog or just the positive example and sampled negatives. In the latter case, changing the negatives changes the denominator. To approximate the full softmax, account for how likely each negative was to be sampled.

### Key Details of Two-Tower Models

**Normalization.** To compare direction alone, normalize the nonzero vectors with $u\leftarrow u/\|u\|_2,\; v\leftarrow v/\|v\|_2$. For unit vectors the dot product equals cosine similarity, and Euclidean distance follows the identity below.

$$\|u-v\| = \sqrt{2-2\langle u,v\rangle}$$

For unit vectors, sorting by decreasing dot product gives the same order as sorting by increasing Euclidean distance. If training uses vector lengths as a signal, search by raw inner product. Normalizing only at serving time can change which item comes first.

**Temperature.** Before applying softmax, divide every score by the same positive number $\tau$.

$$s(u,v) = \frac{\langle u,v\rangle}{\tau}$$

A smaller $\tau$ puts more probability on the highest scores. With fixed scores, dividing every score by the same positive number leaves the top $K$ unchanged. Temperature directly affects which items are likely to be drawn when sampling. It also affects gradients during training.

---

## 2.3.3 YouTubeDNN: From Matching to Predicting the User's Next Action

[YouTube’s candidate generation model](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) uses a viewer’s past behavior and the context at the time to predict which video they may watch next.

### The Asymmetric Two-Tower Architecture

On the user side, the model averages embeddings of watched videos and adds features such as search history. **Example age** measures how far a training example falls before the end of the training window, letting the model distinguish recent events from older ones. Each video has a learned vector on the item side. Treating each video as a class gives the following probability.

$$P(w_t=i|U,C) = \frac{e^{v_i\cdot u}}{\sum_{j\in V}e^{v_j\cdot u}}$$

Since the video corpus is huge, Sampled Softmax enables efficient training.

### Key Engineering Tricks

- **Respect time order.** Use episodes one and two to predict episode three. Including episode four would leak future information.
- **Sample negatives.** Score a subset of the videos and use importance sampling to account for the sampling distribution, saving work per update.
- **Balance examples across viewers.** Drawing a fixed number per viewer limits the influence of highly active users.

---

## 2.3.4 Interactive Demo: The Two-Tower Retrieval Process

The interactive demo below lets you feel the core flow of two-tower retrieval: the item tower encodes all items into a vector index **offline**; online, a user arrives, the user tower encodes their vector **in real time**, and nearest-neighbor search pulls the most similar Top-K candidates from the index. Click "Next" to observe each step.

For user (1,2), which of (2,0) and (0,2) ranks first by dot product? The scores are 2 and 4, so the second wins.

<iframe title="Compare two-tower scores and nearest neighbors" src="../viz/part2-two-tower.html?embed&vizId=part2-two-tower" style="width:100%; height:640px; border:none; border-radius:12px; display:block;" loading="lazy"></iframe>

At step three, compare the approximate results with the exact top $K$ over the full catalog. If the index returns nine of the exact top ten in its own top ten, index recall for that query is $9/10$. That measures how faithfully the index retrieves high scores. To assess reader interest, check subsequent reading behavior.

---

## Common mistakes in 2.3

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Early interaction between towers | Concatenating user/item features early | Destroys the "items precomputable offline" property | Interaction happens only at the final inner product |
| 2 | Scoring mismatch | Normalize only at serving time | Length information is lost | Compare with exact dot products |
| 3 | Trying to change ranks with temperature | Divide every score by 2 | Order stays the same | Check whether selection uses sampling |
| 4 | Treating a second-order FM as linear | Ignore $x_i x_j$ | Pairwise interactions disappear | Revisit the score equation |
| 5 | Leaking future information | Use episode 4 to predict episode 3 | Offline scores look too good | Cut history at prediction time |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| FM | Regroup terms into $V_{item}^T V_{user}$ | Precompute item vectors |
| DSSM | Encode each side and compare directions | Learn matches from clicks |
| YouTubeDNN | Predict the next video from past views | Store a vector per video |
| Unit vectors | A larger dot product means a shorter Euclidean distance | Both exact searches give the same order |

### Common questions

**Q1: Why is the two-tower's "late interaction" actually an advantage?**
> The article vector depends only on the article. A thousand readers opening their home pages can share one index.

**Q2: What are the effects of increasing vs. decreasing the temperature τ?**
> For fixed scores, lower positive temperatures sharpen the distribution and higher ones flatten it. Taking the top $K$ gives the same order. When drawing one item at random, lowering the temperature makes the top item more likely.

**Q3: Both FM and DSSM use inner products — what's the difference?**
> A second-order FM models feature pairs explicitly, using dot products to set their coefficients. DSSM combines features through layers within each tower before comparing the resulting vectors.

### Connections to Later Chapters

- **2.4 (Sequential Retrieval)** upgrades user representation from "single vector" to "multiple vectors / long-short fusion", fixing the single two-tower vector's loss of temporal order.
- **2.5 (Streaming Index)** takes the item vectors produced by two-tower models and organizes them into a streaming index that updates in real time.
- **3.x (Ranking)** the ranking side can use more complex "early interaction" models (such as feature crossing), complementing the two-tower's late interaction.

---

## Practice Problems

**Problem 2.3.1 — FM Complexity Simplification** 🟢 Easy

FM's second-order interaction term in its original form requires pairing $n$ features two by two, with complexity $O(kn^2)$. Write the simplified form, and explain why it only needs $O(kn)$.

<details>
<summary>Show solution</summary>

**Approach:** Recall the expansion of the squared term.

$$\sum_{i<j}\langle v_i,v_j\rangle x_i x_j = \frac{1}{2}\sum_{f=1}^{k}\left(\left(\sum_i v_{i,f}x_i\right)^2 - \sum_i v_{i,f}^2 x_i^2\right)$$

**Answer:** For each latent dimension $f$, the right side only needs one pass over the features $i$ for the sum and the sum of squares, then subtraction: $k$ dimensions × $n$ features → $O(kn)$ instead of $O(kn^2)$.

**Key points:**
- The key trick is turning "sum of pairwise products" into "square of the sum minus sum of the squares".
- This is exactly why FM scales to large sparse data.

</details>

---

**Problem 2.3.2 — Two-Tower Inner Product Reorganization** 🟢 Easy

For one request, drop all terms constant across candidates. The retrieval score is $\text{score}_{FM}=V_{item}^T V_{user}$. Compute it for $V_{user}=[1, 0.6, 0.2]^T$ and $V_{item}=[0.4, 0.5, 0.3]^T$.

<details>
<summary>Show solution</summary>

**Approach:** Multiply component-wise and sum.

$$\text{score} = 1\times0.4 + 0.6\times0.5 + 0.2\times0.3 = 0.4 + 0.3 + 0.06 = 0.76$$

**Key points:**
- The first term multiplies the constant 1 with the item vector's bias/linear part; the latter two terms are latent-vector interactions.
- The item vector is precomputed offline; online, only the user vector is computed plus one inner product.

</details>

---

**Problem 2.3.3 — Normalization and Distance** 🟡 Medium

Given $A=(10,0), B=(1,0), C=(11,11)$, choose A’s neighbor by dot product, cosine, and Euclidean distance before and after normalization. Which comparisons depend only on direction?

<details>
<summary>Show solution</summary>

Compute in the order B, C.

- Dot products are 10 and 110, so C wins. Raw Euclidean distances are 9 and $\sqrt{122}\approx11.05$, so B is closer.
- Cosines are 1 and $1/\sqrt2$. Unit-vector distances are 0 and $\sqrt{2-\sqrt2}\approx0.765$. Both measures favor B. C is long but points 45° away.

**Key points:**
- A raw dot product depends on both length and angle.
- For unit vectors, maximum dot product and minimum Euclidean distance select the same neighbors.

</details>

---

**Problem 2.3.4 — Temperature Effects** 🔴 Hard

Three candidates have raw scores $s_1=2.0, s_2=1.0, s_3=0.0$. Use $p_i=e^{s_i/\tau}/\sum_j e^{s_j/\tau}$ to compute the probabilities at $\tau=0.5$ and $\tau=2.0$. What changes if we take the highest score or draw one item at random?

<details>
<summary>Show solution</summary>

**Approach:** Substitute each case.

τ=0.5: $s/\tau = [4, 2, 0]$, $e^{s/\tau}=[54.6, 7.39, 1]$, sum=63.0 → $p=[0.867, 0.117, 0.016]$.

τ=2.0: $s/\tau = [1, 0.5, 0]$, $e=[2.718, 1.649, 1]$, sum=5.367 → $p=[0.506, 0.307, 0.186]$.

**Answer** Both rank the items 1, 2, 3. Positive temperature preserves the order of fixed scores, so deterministic Top-K stays the same. For a single random draw, the probability of item 1 falls from 0.867 to 0.506.

**Key points:**
- τ scales the logits, reshaping the Softmax.
- During training, temperature affects gradients and can change the learned scores.

</details>

---

**🏆 Challenge: Design a Two-Tower Retrieval Pipeline**

A store has 500 million products and receives 100,000 requests per second at peak. Write a brief design note explaining which signals a two-tower model can use beyond ItemCF, how to refresh both sides and how to decide whether to use ANN.

<details>
<summary>Hint</summary>

A two-tower model can use categories selected during signup. Refresh product vectors periodically, add new arrivals incrementally and encode each user on request. Exhaustive search would require $5\times10^{13}$ dot products per second. Compare ANN and exact top-$K$ overlap, latency and cost on representative queries before choosing index settings.

</details>

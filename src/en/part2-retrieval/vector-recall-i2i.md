<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~30 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Vector Retrieval (I2I)

A reader has just finished article C. We want two related articles for the shelf. Give each article a vector, retrieve the articles closest to C, then let a ranker choose from those candidates. The retrieval step uses one item to find others, hence **item-to-item retrieval** (I2I).

Where do the vectors come from? Imagine a reader opens A, B, C, D and E in that order. We can learn from this visit by using one article to predict other articles in the same visit. First we have to decide which pairs count.

## 2.2.0 What counts as a neighbour?

![With C at the centre, radius 1 gives B and D. Radius 2 adds A and E.](../images/item-context-pairs.svg)

The **radius** tells us how far to look on each side of the centre. With radius 1, C has two neighbours, B and D. A has just one, B. Taking each position as the centre in turn gives $1+2+2+2+1=8$ pairs. Direction matters here. Predicting C from B and predicting B from C give separate training examples.

With radius 2 the counts are 2, 3, 4, 3 and 2. That makes 14 pairs. If the five articles form an unordered basket, each pairs with all four others, giving $5\times4=20$ pairs.

**Can we use D to train C?** Complete visits in the training period can teach us which articles occur together. To evaluate next-click prediction after C, split the data by time first. Keep future clicks out of both the training data and the history used for that query.

## 2.2.1 Word2Vec: The Theoretical Foundation of Sequence Modeling

Think of a visit as a sentence and article IDs as words. Word2Vec offers two ways to predict words. Skip-Gram predicts neighbours from a centre word. CBOW predicts the centre from its context. We will use Skip-Gram to follow one training pair.

### The Skip-Gram Model

Suppose the centre is C and we observe D nearby. Look up the centre vector $v_C$ and the context vector $u_D$. Their dot product scores this pair. Softmax gives a probability over the candidate set $V$.

$$P(D\mid C)=\frac{\exp(u_D^\top v_C)}{\sum_{x\in V}\exp(u_x^\top v_C)}$$

The denominator includes every candidate. The same article can have different values in the centre and context tables. The [Word2Vec appendix](../appendix/word2vec.md) illustrates both lookups.

### The Guess-the-Neighbor Game

For a small calculation, consider just three candidates. The exponentiated scores of B, D and E are 3, 6 and 1. D gets probability $6/(3+6+1)=0.6$. Observing D as a neighbour encourages the model to increase this probability.

### Negative Sampling Optimization

With a million articles the denominator has a million terms. Skip-Gram with negative sampling (SGNS) changes the task. Given an observed pair (C, D), draw $k$ examples from a noise distribution and learn to distinguish them from the observed pair. Write the score as $s(C,x)=u_x^\top v_C$. For one draw of the noise examples we maximise

$$\log\sigma(s(C,D))+\sum_{i=1}^{k}\log\sigma(-s(C,n_i))$$

Here $\sigma(x)=1/(1+e^{-x})$. The first term rewards a high score on the observed pair. The others reward low scores on noise pairs. A noise sample tells us nothing about whether the reader dislikes that article. The sigmoid values need not sum to one. Sampled Softmax serves a different purpose, approximating the normalised classification objective.

## 2.2.2 Build training pairs from clicks

The original Item2Vec formulation uses an unordered basket of interactions. Swap B and E and all 20 pairs stay the same. With a local window the order matters. At radius 1, C used to pair with B and D. After the swap it pairs with E and D. Both sampling rules can use the same scoring function.

![Skip-Gram predicts nearby words from a centre word. Replace the words with article IDs to learn article vectors.](../images/part2-i2i-word2vec.svg)

### Model implementation

Let $N(i)$ contain the other positions paired with position $i$. A basket includes every other position. A window includes only those within the radius. This code constructs pairs by position. Five distinct IDs make counting easy.

```python
def pairs(items, radius=None):
    for i, center in enumerate(items):
        for j, neighbor in enumerate(items):
            if i != j and (radius is None or abs(i - j) <= radius):
                yield center, neighbor

items = "ABCDE"
print([len(list(pairs(items, r))) for r in (1, 2, None)])
```

The output is `[8, 14, 20]`. This code only builds training examples. With full Softmax we would sum the log probabilities of the observed pairs. With SGNS we draw noise examples for each pair and sum the objectives from the previous section.

**From vectors to a shortlist.** Suppose we use the trained centre vectors for retrieval and normalise each to unit length. C has vector $(1,0)$. The candidates B, D and E have vectors $(0.8,0.6)$, $(0.6,0.8)$ and $(0,1)$. Their dot products with C are 0.8, 0.6 and 0. The top two are B and D. In practice we can filter out articles already read and use an [approximate nearest-neighbour index](streaming-index.md) for speed.

## 2.2.3 EGES: Enhancing Sequences with Attribute Information

A new article has no clicks and no reliable ID vector yet. If we have seen the author and category before, their vectors give the article a starting point.

### Building the Item Relation Graph

Within a session, each pair of consecutive clicks adds a directed edge. If D followed C three times and E followed C once, a weighted walk from C takes the edge to D with probability $3/(3+1)=0.75$. Write $M_{ij}$ for the count from $i$ to $j$. For a node with outgoing edges, the probability of taking one such edge is

$$P(j\mid i)=\frac{M_{ij}}{\sum_{k\in N_+(i)}M_{ik}}$$

$N_+(i)$ contains the items reachable in one step from $i$. Stop the walk at a node with no outgoing edges. The visited items form a sequence from which we can draw training pairs.

### Fusing Side Information

GES averages the item ID vector and its attribute vectors. EGES learns scores $a_v^j$ for each item and converts them to weights with Softmax. Index 0 denotes the ID and indices 1 through $n$ denote attributes.

$$\alpha_v^j=\frac{e^{a_v^j}}{\sum_{r=0}^n e^{a_v^r}},\qquad H_v=\sum_{j=0}^n\alpha_v^j W_v^j$$

![For products, EGES combines vectors for ID, brand and category. Known attributes can give a new product its first vector.](../images/part2-i2i-eges.svg)

Suppose the exponentiated scores for ID, author and category are 1, 3 and 2. Their sum is 6, so the author receives half the weight. If the first coordinates are 0, 1 and 0, the combined first coordinate is 0.5. An unweighted average would give one third.

During training, the dot product of $H_v$ and the context vector $Z_u$ helps predict whether the pair came from an observed context. Set $p=\sigma(H_v^\top Z_u)$ and let $y$ be 0 or 1. Minimise the binary cross-entropy $-[y\log p+(1-y)\log(1-p)]$.

**With no interactions**, the new ID has no trained weights either. The paper initialises a new item by averaging its known attribute vectors. If both the author and the category are unseen, consider content features or reserve some space for exploration.

## 2.2.4 Airbnb: Baking Business Objectives into the Sequence

A traveller looks at a few homes and eventually books one. The first home they saw might be many clicks away from the booking. A local window can miss that connection.

### Business-Oriented Sequence Construction

Group consecutive views into sessions. Both sessions with a booking and those with browsing alone can provide local pairs. Only the former have a final booking to learn from.

### The Global Context Mechanism

![Every earlier view can pair with the booked listing, even when the two are far apart.](../images/part2-i2i-airbnb.svg)

Suppose someone views L₁, L₂ and L₃, then books B. A radius of 1 pairs L₁ with L₂. Using the booking as global context adds (L₁, B), (L₂, B) and (L₃, B).

For a session with a booking, let $b$ denote the booked listing and $I$ the positions of the earlier views. Add the following term to the objective for local pairs and noise pairs.

$$\sum_{i\in I}\log\sigma(v_{l_i}^{\top}v_b)$$

Each earlier view contributes one term. Sessions without a booking contribute none. These observations can reveal associations, but they cannot tell us whether a particular view caused the booking.

### Market-Aware Negative Sampling

Imagine comparing homes in Kyoto. If all noise examples come from Paris, the model can separate them by city alone. Sampling some negatives in Kyoto encourages the model to distinguish homes within that market. Each such noise pair $(l,m)$ contributes $\log\sigma(-v_l^\top v_m)$.

## Common mistakes in 2.2

| Possible mistake | How to check |
|---|---|
| Treating a basket as ordered | Swap two clicks and compare the sets of pairs. |
| Reading co-occurrence as a next-click prediction | Check whether the window looks left and whether evaluation used future records. |
| Treating SGNS scores as choice probabilities | Add up the sigmoid values for the candidates. |
| Assuming a new ID has learned weights | Check its training history and which attribute vectors exist. |
| Assuming every visit ends in a booking | Keep only the local objective for visits without a booking. |

## Chapter Summary

### Quick reference

| Method | Training signal | Condition to remember |
|---|---|---|
| Skip-Gram | Centre and neighbour | The radius changes the sample. |
| Item2Vec | Items in the same basket | The original formulation ignores order within the basket. |
| EGES | Graph walks and attributes | Only some attributes of a new item may be known. |
| Airbnb example | Local views and final bookings | Only some sessions have a booking. |

### Common questions

**When does radius 2 give the full basket?** With at most three positions, every pair lies within two steps.

**Do the EGES weights depend on the current query?** Here the model learns them per item. For a given model version the same item keeps the same weights.

**Does the best retrieval score guarantee first place?** Retrieval finds candidates. A ranker can consider the current user and situation, and a reranker can change which items sit next to each other.

### Connections to Later Chapters

[A two-tower model](two-tower.md) can replace the seed item with a user representation. [Sequential retrieval](sequence-recall.md) makes further use of the order of recent actions.

Read the original papers on [Skip-Gram and negative sampling](https://proceedings.neurips.cc/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html), [Item2Vec](https://arxiv.org/abs/1603.04259), [EGES](https://arxiv.org/abs/1803.02349) and [bookings at Airbnb](https://doi.org/10.1145/3219819.3219885).

## Practice Problems

**2.2.1 · Negative sampling**  An observed pair and two noise pairs have scores $s_+,s_1,s_2$. Write the three log terms to maximise for this draw.

<details>
<summary>Check the signs</summary>

$\log\sigma(s_+)+\log\sigma(-s_1)+\log\sigma(-s_2)$. Two noise samples require just three dot products in all. For vectors of dimension $d$, the dot-product cost changes from $O(|V|d)$ for the full denominator to $O((k+1)d)$.

</details>

**2.2.2 · Pairing rules**  Swap B and E in A, B, C, D, E. Write down the neighbours of C at radius 1. Do the neighbours in the full basket change?

<details>
<summary>Check the new order</summary>

The new order is A, E, C, D, B. The window gives E and D. The full basket still gives A, B, D and E because the order does not affect the set.

</details>

**2.2.3 · Attribute weights**  The weights of ID, author and category are 1/6, 3/6 and 2/6. The second coordinates of their vectors are 1, 0 and 1. Find the second coordinate of the combined vector.

<details>
<summary>Check each contribution</summary>

$1/6+0+2/6=1/2$. Equal weights would give $2/3$. To decide which improves retrieval, compare them on held-out interactions.

</details>

**2.2.4 · Booking signal**  A session contains three views and no booking. How many extra booking terms does it contribute? In a booked session, what happens to a term as its dot product increases?

<details>
<summary>Compare objective and loss</summary>

No booking means zero extra terms. With a booking, a larger dot product moves $\log\sigma(x)$ towards zero from below. To write a loss to minimise, negate the term.

</details>

**Challenge · New items**  A shop adds 100,000 products daily. Four in five get fewer than five interactions in their first week. Design separate retrieval strategies for products with zero and a few interactions. Give one way to measure their effect.

<details>
<summary>One testable approach</summary>

Index products without interactions using the mean of known attribute vectors. Reserve a few exploration slots for those with no known attributes. Add behaviour signals as clicks arrive. Hold out the next week of clicks and measure, for each group, how often the clicked new item appears in the top 50 candidates. Use the same queries and eligible products for both systems.

</details>

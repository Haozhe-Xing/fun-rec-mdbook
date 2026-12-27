<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~25 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Methodology</span>
</div>

# Word2Vec Deep Dive

> 📝 **Why this is a separate appendix:** Section 2.2.1 of [2.2 Vector Retrieval (I2I)](../part2-retrieval/vector-recall-i2i.md) covers only the Skip-Gram intuition and its transfer to recommendation. This appendix fills in what was left out — **the CBOW architecture, the structural details of the two center/context embedding tables, the precise mathematical form of negative sampling, and the arithmetic (analogy) properties of word vectors** — so that you thoroughly understand the underlying engine before using Item2Vec / EGES / Airbnb.

The goal of Word2Vec is plain: from **large amounts of unlabeled text**, learn a **low-dimensional dense vector** for every word such that:

- semantically similar words end up close to each other in the vector space;
- relations between words are reflected through **vector arithmetic**.

These representations can be fed directly into downstream tasks such as text classification, machine translation, and information retrieval — and in recommendation, the method was transferred "structurally isomorphically" into Item2Vec.

---

## 1. Motivation: From One-Hot to Dense Vectors

The earliest and most direct approach encodes words with **one-hot encoding**: with a vocabulary size of $V$, the $i$-th word is a $V$-dimensional vector with a 1 in position $i$ and 0s elsewhere. It is intuitive but has three fatal flaws:

| Flaw | Explanation |
|------|------|
| Curse of dimensionality | $V$ often reaches the millions; the vectors are huge and sparse |
| No semantics | The one-hot inner product of any two different words is 0, so "cat" and "dog" are treated as unrelated |
| No syntax | Relations such as singular/plural and tense are lost entirely |

What we need is a representation that is **both low-dimensional and able to carry semantic/syntactic information** — exactly the problem Word2Vec solves.

---

## 2. The Distributional Hypothesis and the Context Window

The theoretical foundation of Word2Vec is the linguistic **distributional hypothesis** (Firth, 1957):

> *"You shall know a word by the company it keeps."*
> The meaning of a word is determined by the words that appear around it.

![Context window illustration: the center word loves and the co-occurring words within sliding window m=2](../images/word2vec-context.svg)

The model walks through every word in the corpus and adjusts the word vectors so that the "predicted context" matches the "actual context in the corpus" as closely as possible. Concretely, if the center word $w_t$ sits at position $t$, its context is the words within the window $m$: $w_{t-m},\dots,w_{t-1},w_{t+1},\dots,w_{t+m}$.

---

## 3. Two Architectures: Skip-gram and CBOW

Word2Vec comprises two mirror-symmetric models. In [2.2.1](../part2-retrieval/vector-recall-i2i.md) we used only Skip-Gram; here we add CBOW as well.

![Skip-gram vs. CBOW architecture comparison](../images/word2vec-arch.svg)

### 3.1 Skip-gram: Predict the Context from the Center Word

Given a center word, the model predicts the probability of its context words appearing. For a context word $w_{t+j}$ inside the window, the conditional probability is

$$
P(w_{t+j}\mid w_t)=\frac{e^{\mathbf{v}_{w_{t+j}}^\top \mathbf{v}_{w_t}}}{\sum_{k=1}^{V}e^{\mathbf{v}_{w_k}^\top \mathbf{v}_{w_t}}}
$$

where $\mathbf{v}_{w_i}$ is the vector representation of word $w_i$ and $V$ is the vocabulary size. Walking through the whole corpus, the likelihood is

$$
\prod_{t=1}^{T}\prod_{-m\le j\le m,\;j\ne 0} P(w_{t+j}\mid w_t)
$$

### 3.2 CBOW: Predict the Center Word from the Context

CBOW (Continuous Bag of Words) predicts the center word from all its neighbors. Let $C_t$ contain the positions in the window other than the center. Average their input vectors, then score each candidate using its output vector $\mathbf u$.

$$
\mathbf h_t=\frac{1}{|C_t|}\sum_{i\in C_t}\mathbf v_{w_i},\qquad P(w_t\mid C_t)=\frac{\exp(\mathbf u_{w_t}^{\top}\mathbf h_t)}{\sum_{k=1}^{V}\exp(\mathbf u_k^{\top}\mathbf h_t)}
$$

> In “drink hot coffee,” Skip-gram uses “hot” to predict “drink” and “coffee” separately. CBOW averages the vectors for “drink” and “coffee” to predict “hot.” Skip-gram gives a training signal for each pair. Swapping the two neighbors makes no difference to either basic model.

---

## 4. Model Structure and the Two Embedding Tables

In Skip-gram, the same word can appear as a center word or as a context word. The model learns separate parameters for those roles. Each side of the dot product comes from a different table.

![Model structure: the center-word table W and the context-word table Wᶜ belong to two different spaces](../images/word2vec-structure.svg)

Taking Skip-gram as an example, let the vector dimension be $D$; there are **two** embedding tables:

- the center-word table $\mathbf{W}\in\mathbb{R}^{V\times D}$
- the context-word table $\mathbf{W}^c\in\mathbb{R}^{V\times D}$

The forward computation proceeds as follows:

1. Input the one-hot representation $\mathbf{x}_t\in\{0,1\}^V$ of the center word;
2. Look up the center-word vector $\mathbf{v}_{w_t}=\mathbf{x}_t^\top\mathbf{W}$;
3. Compute $\mathbf W^c\mathbf v_{w_t}$ to score all $V$ candidates. The vocabulary ID of $w_{t+j}$ selects the target row. The index $t+j$ gives its position in the sentence.
4. Apply the Softmax to output context-word probabilities.

> **Which table should you use for retrieval?**
> A cross-table dot product scores a center–context pair. To find words used in similar contexts, look up both words in $\mathbf W$ after training and compare their vectors by cosine similarity. You can also try averaging the tables and compare retrieval quality on held-out data.

---

## 5. Distinguishing observed pairs from noise with negative sampling

**SGNS** uses one positive and $k$ noise terms to distinguish data pairs from noise pairs. Its scores do not give a normalized distribution over the vocabulary. Sampled Softmax uses sampling to approximate the normalized classification objective.

Taking Skip-gram as an example, the original objective is replaced with:

$$
\log\sigma\!\left(\mathbf{v}_{w_{t+j}}^\top\mathbf{v}_{w_t}\right)
+\sum_{i=1}^{n_{\mathrm{neg}}}\mathbb{E}_{w_i\sim P_n(w)}\big[\log\sigma\!\left(-\mathbf{v}_{w_i}^\top\mathbf{v}_{w_t}\right)\big]
$$

where $\sigma(x)=\frac{1}{1+e^{-x}}$ is the sigmoid, $n_{\mathrm{neg}}$ is the number of negative samples, and $P_n(w)$ is the negative sampling distribution. The original paper takes

$$
P_n(w)=\frac{\mathrm{count}(w)^{3/4}}{\sum_{w'}\mathrm{count}(w')^{3/4}}
$$

> Suppose we observe “drink, coffee” and sample “wheel” and “coast” as noise. Write the three dot products as $s_+,s_1,s_2$. We maximize $\log\sigma(s_+)+\log\sigma(-s_1)+\log\sigma(-s_2)$. The first term rewards a high score for the observed pair. The other two reward low noise scores. The three sigmoid outputs need not sum to one. With $k$ draws per observed pair, the dot products cost $O((k+1)D)$ compared with $O(VD)$ for full Softmax.

> **The noise distribution affects training.**
> Raising counts to the power $3/4$ narrows the odds gap between common and rare words compared with sampling in proportion to counts. Rare words get more chances to serve as noise. Measure long-tail recall to see whether this helps retrieval.

---

## 6. Vector Arithmetic: The Analogy Property

The most fascinating discovery about Word2Vec is that in the trained vector space, **semantic relations can be expressed through vector addition and subtraction**. The classic example:

$$
\mathbf{v}_{\text{king}}-\mathbf{v}_{\text{man}}+\mathbf{v}_{\text{woman}}\approx\mathbf{v}_{\text{queen}}
$$

This means that analogies like "king − man + woman ≈ queen" are encoded into the geometric structure. In recommendation, the analogous property reads as "the difference between item A and item B roughly equals the difference between item C and some item D" — exactly the theoretical grounding that later lets semantic IDs and vector retrieval perform "computable analogies".

---

## 7. From Word2Vec to Recommendation: The Item2Vec Bridge

Transferring Word2Vec to recommendation takes just one **structural isomorphic substitution** (details in [2.2.1](../part2-retrieval/vector-recall-i2i.md)):

| Text world | Recommendation world |
|----------|----------|
| Word | Item |
| Sentence | User interaction sequence |
| Word co-occurrence | Items interacted with by the same user |

After the substitution:

- Skip-gram + negative sampling → becomes the training prototype of Item2Vec directly;
- the learned item vectors → enable I2I retrieval through nearest-neighbor search;
- EGES incorporates item attributes, and Airbnb also samples negatives from the same market.

> Decide what counts as co-occurrence first. How might a pair of products bought in one basket differ from a pair viewed in consecutive clicks?

---

## Chapter Summary

- Word2Vec uses the **distributional hypothesis** to turn "co-occurrence" into "dense semantic vectors", fixing the three flaws of one-hot: high dimensionality, sparsity, and no semantics.
- **Skip-gram** predicts individual neighbors from the center word. **CBOW** combines neighbors to predict the center word.
- Skip-gram learns a center table $\mathbf W$ and a context table $\mathbf W^c$. The center table alone can be used to retrieve similar words.
- Each positive pair gives $k+1$ binary terms. Sampling with $P_n(w)\propto\mathrm{count}(w)^{3/4}$ increases the relative representation of infrequent words.
- Word vectors support **analogical arithmetic**, providing the theoretical underpinning for semantic IDs and vector retrieval.
- Through the isomorphic substitution "word → item, sentence → behavior sequence", Word2Vec becomes the engine of **Item2Vec** and the subsequent I2I methods directly.

### Connections to Later Chapters

- **Prerequisite:** Section 2.2.1 of [2.2 Vector Retrieval (I2I)](../part2-retrieval/vector-recall-i2i.md) cites this appendix briefly as the "theoretical basis of sequence modeling"; after reading the appendix, revisiting that section will make it clearer why Item2Vec / EGES / Airbnb are designed the way they are.
- **What follows:** [2.3 Two-Tower Models (U2I)](../part2-retrieval/two-tower.md) retrieves with dense vectors from a "user tower + item tower", carrying forward the "dense item vectors" idea here; [6.4 Codebook Quantization and Semantic IDs](../part6-gr-basic/codebook-quantization.md) inverts "discrete words → continuous vectors" into "continuous vectors → discrete semantic IDs" — worth reading side by side.

---

## Practice Problems

<details>
<summary><b>Problem A.1 — The two-table misconception</b> 🟢 Easy</summary>

A reader takes the cosine between the center vector of “coffee” and the context vector of “tea” to find similar drinks. Does this give the similarity of the two words in the center table?

**Approach:** Revisit Section 4 — $\mathbf{v}_{w_t}$ comes from $\mathbf{W}$, while $\mathbf{v}_{w_{t+j}}$ comes from $\mathbf{W}^c$.

**Answer** No. Both vectors have the same length, so the cosine exists, but the two tables can learn different vectors for “tea.” Compare two rows of $\mathbf W$ for center-word similarity. To score “tea” as a neighbor of “coffee,” use the dot product of the center vector for “coffee” and the context vector for “tea.”

</details>

<details>
<summary><b>Problem A.2 — Negative-sampling scaling</b> 🟡 Medium</summary>

The negative sampling distribution uses $P_n(w)\propto \mathrm{count}(w)^{3/4}$ rather than raw word frequency. If one word appears 16 times and another appears 81 times, compute their relative weight ratio after the $3/4$ power (i.e., $81^{3/4}/16^{3/4}$), and explain the effect of this design on low-frequency words.

**Approach:** $16^{3/4}=(2^4)^{3/4}=2^3=8$; $81^{3/4}=(3^4)^{3/4}=3^3=27$.

**Answer:** The relative weight ratio is $27/8\approx 3.375$. Note that the frequency ratio is $81/16\approx 5.06$; after the $3/4$ power the gap gets **compressed** (5.06 → 3.375), which effectively **lifts the probability of low-frequency words** being drawn as negative samples — so the model learns discriminative vectors for rare words too, easing the long-tail problem.

</details>

<details>
<summary><b>Problem A.3 — From word pairs to item pairs</b> · Challenge</summary>

A user views A, B and C in order. Which items form positive pairs with A if only immediate neighbors count? What changes under the unordered set in [Section 2.2.1](../part2-retrieval/vector-recall-i2i.md)? Both methods use SGNS with two noise draws per positive pair. Count the binary terms with A as the center.

**Approach** List the positive pairs first, then add the noise terms for each pair.

**Answer** The adjacent window gives only (A, B), for 3 terms. The unordered set also includes (A, C), for 6 terms. Item2Vec replaces words with items and keeps the same binary SGNS objective per positive pair. Changing how we form the pairs changes the training signal.

</details>

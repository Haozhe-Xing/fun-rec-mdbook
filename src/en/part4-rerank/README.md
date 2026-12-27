<div class="part-banner">
<h1>Part 4 · Reranking a whole list</h1>
</div>

Two excellent tutorials may teach the same solution. Use similarity to choose a second article, then see how a different reading goal can reverse the decision.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [4.1 Greedy Re-ranking](./greedy-rerank.md) | Work out the next MMR pick by hand and compare two sets using a determinant. |
| [4.2 Personalized Re-ranking](./personalized-rerank.md) | Study how PRM accounts for the other items on screen and how PRS compares possible orders. |

## What You'll Be Able to Do After This Part

You have picked the first article. B has relevance 0.90 and similarity 0.95 to that article. The corresponding values for C are 0.80 and 0.20. Which takes second place when relevance and the redundancy penalty carry equal weight?

<details>
<summary>Check your reasoning</summary>

MMR gives B a score of 0.5 × 0.90 − 0.5 × 0.95 = −0.025. C gets 0.5 × 0.80 − 0.5 × 0.20 = 0.30 and takes the slot. B would win on relevance alone. Its negative score here means the penalty outweighs the gain.

</details>

## Core Concepts

**MMR** measures the largest similarity to an item already selected. A **DPP** can score a set as a whole. Given a positive semidefinite similarity matrix $S$ and nonnegative quality weights $r$, form $L = \text{Diag}(r)\cdot S \cdot \text{Diag}(r)$. For sets of the same size, the submatrix determinant reflects both quality and vector directions.

**Sets and orders** answer different questions. Shuffling the same articles preserves the set but may change the experience. There are $n!$ orders of $n$ distinct articles, so large lists call for a shortlist of permutations.

## Prerequisites

Start with the scoring function $f$ in [Part 3](../part3-ranking/README.md). The DPP derivation uses determinants and positive semidefinite matrices. The [book home page](../README.md) also has a short selection example.

## Tips for This Part

In the three-out-of-five exercise in Section 4.1, rescore the remaining articles after each pick. Keep the original ranking and mark the first reversal.

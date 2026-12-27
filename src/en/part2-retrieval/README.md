<div class="part-banner">
<h1>Part 2 · Retrieving candidates quickly</h1>
</div>

Retrieval selects a shortlist for the ranker. You will find similar articles using saved items, vectors and event order, then compare the methods on the same held-out clicks.

Take 100 requests and hold out one clicked article for each. Use only the history available at the time. If 73 of the top-20 lists contain the target, the hit rate is 73%. A ranker restricted to those lists can put the target first at most 73 times.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [2.1 Collaborative Filtering](./collaborative-filtering.md) | Calculate similarity from shared saves and investigate the effect of popular articles. |
| [2.2 Vector Retrieval (I2I)](./vector-recall-i2i.md) | Move a window along a click sequence and count the training pairs for a chosen item. |
| [2.3 Two-Tower Models (U2I)](./two-tower.md) | Precompute item vectors and find neighbours for one user vector at request time. |
| [2.4 Sequential Retrieval](./sequence-recall.md) | Swap two clicks and compare what the model can learn about long-term interests and recent intent. |
| [2.5 Streaming Index Retrieval](./streaming-index.md) | Check when a new article becomes searchable after a batch rebuild or an incremental update. |

## What You'll Be Able to Do After This Part

A second retriever hits the target on 35 requests, including 28 that the first one gets right. How many requests have a hit if you keep the full union? What if the combined list still has a limit of 20?

<details>
<summary>Check your reasoning</summary>

The second retriever adds seven hits. The union covers 73 + 35 − 28 = **80 requests**. Deduplicating and trimming the result to 20 can drop a target. Measure hit rate after trimming, along with latency, to compare the systems fairly.

</details>

## Core Concepts

**ItemCF and UserCF** find similar items or readers through shared interactions. Swing reduces the contribution of a pair of readers who have many items in common. Matrix factorisation uses short vectors to represent interaction patterns.

**I2I** starts with a known item. **U2I** starts with a user representation. Two towers encode each side separately so that you can index item vectors in advance. Compare vectors using exact dot products or approximate nearest neighbour search (ANN). Even a new item with a vector can be invisible if the index is stale.

**MIND** represents several interests with separate vectors. **SDM** combines long-term and recent behaviour. When you reach streaming retrieval, compare how Trinity records interests with how vector quantisation (VQ) updates an index.

## Prerequisites

Review [the shelf in Section 1.1](./../part1-introduction/recommender-system-basics.md) and [the map in Section 1.2](./../part1-introduction/book-overview.md). Collaborative filtering uses intersections and square roots. The two-tower lesson uses dot products.

## Tips for This Part

Start with Sections 2.1 and 2.2. Write down which events each method can observe. In Section 2.3, verify the factorisation machine identity with small numbers. Summing by dimension reduces the cost of the second-order term to $O(kn)$ for $n$ nonzero features with $k$-dimensional vectors.

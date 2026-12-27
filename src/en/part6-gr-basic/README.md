<div class="part-banner">
<h1>Part 6 · Foundations of generative recommendation</h1>
</div>

Represent an item as a short code, trace the model predicting one token at a time and look up the article it produced. You can then distinguish a poor recommendation from a code that has no matching item.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [6.1 The Generative Recommendation Paradigm](./gr-paradigm.md) | Write a scoring target and a generation target for the same browsing history. |
| [6.2 Architectural Foundations of Generative Recommendation](./gr-architecture.md) | Cover up future events in a sequence and check what is visible at prediction time. |
| [6.3 LLM Foundations & the Recommendation Mapping](./llm-foundation.md) | Compare examples for predicting the next text token and predicting an item. |
| [6.4 Codebook Quantization & Semantic IDs](./codebook-quantization.md) | Quantise item vectors with a codebook and handle items that share a code. |

## What You'll Be Able to Do After This Part

Your whole catalogue has three articles with IDs `[2, 4]`, `[2, 7]` and `[5, 1]`. The model starts with `2`. If the result must correspond to a real article, which tokens can follow?

<details>
<summary>Check your reasoning</summary>

Only `4` and `7`. The codebook contains `1`, but the catalogue has no article with ID `[2, 1]`. You can constrain the next token to valid continuations and check that the article is still available at serving time.

</details>

## Core Concepts

A **codebook** holds a collection of vectors. **Residual quantisation** encodes what the preceding step has yet to represent. The indices of the selected entries form a semantic ID. Shared prefixes can suggest similarity without guaranteeing a shared human category. See [the TIGER retrieval experiments](https://arxiv.org/abs/2305.05065).

A **causal mask** restricts the positions visible during training. **Candidate constraints** restrict which item codes can be generated.

## Prerequisites

Review scoring and generation in [1.1](./../part1-introduction/recommender-system-basics.md) and [1.2](./../part1-introduction/book-overview.md). For item vectors, see [2.3 on two towers](./../part2-retrieval/two-tower.md).

## Tips for This Part

Add an article that also has code `[2, 4]`. Append a distinct token to each of the two colliding IDs. Check whether the old code still identifies one article.

<div class="part-banner">
<h1>Part 5 · Exposure bias, cold start and generative recommendation</h1>
</div>

An old article has 1,000 impressions. A new one has none. Learn which differences can be estimated from the logs and when you need fresh exposure or additional information about the content.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [5.1 Debiasing](./debiasing.md) | Separate position effects from article appeal and calculate inverse propensity weights. |
| [5.2 Cold Start](./cold-start.md) | Find a candidate source for a new article that has no clicks yet. |
| [5.3 Evolution of the Generative Paradigm](./generative-trend.md) | Compare the data needed for candidate scoring and for generating item IDs from a history. |

## What You'll Be Able to Do After This Part

A randomised display policy shows A with probability 0.5, B with 0.1 and C with 0. What weight does each observed record get? Can this log tell you how readers respond to C?

<details>
<summary>Check your reasoning</summary>

Take reciprocals. Each observation of A gets weight 2 and each observation of B gets 10. C never has a chance to appear, so reweighting cannot recover its click performance. One option is to reserve some suitable impressions for randomly selected new items and log the sampling probabilities.

</details>

## Core Concepts

**Inverse propensity scoring (IPS)** weights observed losses by $1/P(\text{observed})$. An unbiased estimate over the full target set needs the correct observation probabilities and a positive probability of observation for each target. Rare observations can have very large weights. Clipping may reduce variance at the cost of bias. See [Schnabel et al.](https://proceedings.mlr.press/v48/schnabel16.html).

**Cold start** means there is little history to learn from. Content features can get a new article onto the shortlist. Only feedback tells you how readers respond. A generative model trained on the same logs may also learn the old exposure patterns.

## Prerequisites

Review the pipeline in [Part 1](../part1-introduction/README.md), candidate sources in [Part 2](../part2-retrieval/README.md) and scoring targets in [Part 3](../part3-ranking/README.md).

## Tips for This Part

For a missing click, check the impression log and then the position on screen. Distinguish an item that was never served, one served but possibly unseen, and one seen but skipped.

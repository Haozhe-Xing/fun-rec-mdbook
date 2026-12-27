<div class="part-banner">
<h1>Part 3 · Ranking the candidates</h1>
</div>

Use one shortlist to predict which article a reader will open and whether they will finish it. These goals can put different articles first. Work through the numbers before choosing the inputs to the model.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [3.1 Wide & Deep](./wide-and-deep.md) | Compare familiar combinations with combinations the model has never seen. |
| [3.2 Feature Crossing](./feature-crossing.md) | Pair a reader preference with an article topic to identify an effect neither field captures alone. |
| [3.3 Sequence Modeling](./sequence-modeling.md) | Find the past events relevant to each candidate and compare DIN with DIEN. |
| [3.4 Multi-Objective Optimization](./multi-objective.md) | Separate clicks from completed reads and check which events have labels. |
| [3.5 Multi-Scenario Modeling](./multi-scenario.md) | Compare the meaning of a given score on a home page and a search page. |

## What You'll Be Able to Do After This Part

Article A has a 30% click rate. Of the readers who click, 20% finish. For B the figures are 15% and 60%. If you show one article per visitor, which one should lead for completed reads per impression?

<details>
<summary>Check your reasoning</summary>

Finishing requires opening the article. A has a completion probability of 0.30 × 0.20 = 6% per impression. B has 0.15 × 0.60 = 9%. A wins on clicks and B on completed reads. The second probability is conditional on a click.

</details>

## Core Concepts

**Feature crosses** represent the effect of two fields occurring together. Wide & Deep combines explicit crosses with learned patterns. FM and DeepFM use vectors for pairwise interactions.

**Multi-task learning** shares some parameters across objectives. MMoE and PLE explore what to share. ESMM uses the conditional relationship between impressions, clicks and conversions. **Multi-scenario models** handle differences in the data from distinct pages or entry points.

## Prerequisites

Review lookups and buckets in [Section 1.3](../part1-introduction/feature-embedding-basics.md). Section 3.4 uses joint and conditional probability.

## Tips for This Part

Make two rows in an impression log. One reader never clicked and another clicked but stopped halfway. Decide which rows can train a click model, a completion model conditional on clicking, and a completion model per impression.

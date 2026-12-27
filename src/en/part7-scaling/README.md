<div class="part-banner">
<h1>Part 7 · Scaling ranking models</h1>
</div>

Consider a reader with 1,000 past events and 100 candidate articles. Encoding the entire history afresh for each candidate repeats a lot of work. Learn to locate reusable computation and compare quality, memory use and latency.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [7.1 HSTU and scaling laws](./hstu.md) | Put clicks, saves and impressions on a timeline and mark where HSTU can make predictions. |
| [7.2 The Generative Ranking Paradigm](./generative-ranking.md) | Count the labels per batch when sequences are organised by item or by action. |
| [7.3 MTGR: A Hybrid Paradigm](./mtgr.md) | Identify how MTGR incorporates candidate features into a sequence model. |
| [7.4 RankMixer: A Hardware-Efficient Architecture](./rankmixer.md) | Read the RankMixer efficiency measurements and distinguish operation counts from elapsed time. |
| [7.5 OneTrans: A Unified Transformer](./onetrans.md) | Separate reusable history representations from candidate-specific work in OneTrans. |

## What You'll Be Able to Do After This Part

A batch has two sequences of lengths 10 and 100. Both are padded to 100. How many positions are useful? Can you infer the time saved by removing padding from that fraction alone?

<details>
<summary>Check your reasoning</summary>

There are 110 useful positions out of 200. Padding accounts for 45%. Attention kernels, memory access and parallelism also affect latency. Removing 45% of positions does not guarantee a 45% speedup.

</details>

## Core Concepts

A **scaling law** describes how an observed quality metric changes with data, parameters or compute over a range of experiments. [A 2022 study](https://arxiv.org/abs/2208.08489) examined these relationships in recommendation. The [HSTU paper](https://proceedings.mlr.press/v235/zhai24a.html) studied large-scale behavioural sequences. Check the task, metric and range of each fit.

**Throughput** counts requests per unit of time. **Tail latency** describes the slower requests. Larger batches can improve throughput while adding queueing time.

## Prerequisites

Review [Part 1](./../part1-introduction/README.md), [3.2 on feature crosses](./../part3-ranking/feature-crossing.md) and [Part 6](./../part6-gr-basic/README.md) to separate features, model architecture and training objective.

## Tips for This Part

Annotate benchmark tables with the hardware, numerical precision, batch size, history length and candidate count. When the settings differ, describe each result in its own context.

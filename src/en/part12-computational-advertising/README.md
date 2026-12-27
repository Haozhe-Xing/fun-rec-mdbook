<div class="part-banner">
<h1>Part 12 · Computational advertising</h1>
</div>

Trace an ad impression from eligibility to allocation and payment. Then use the logs to distinguish a recorded conversion from an extra conversion caused by the ad.

The topic groupings draw on Liu Peng’s open course on computational advertising. The later sections also cover retrieval, recommendation and experiments.

![Demand, exchange and supply in programmatic advertising](../images/part12-ecosystem.svg)

## What This Part Covers

| Section | What to try |
| --- | --- |
| [12.1 The Advertising Panorama and Ecosystem](./advertising-panorama.md) | Identify the advertiser, DSP, exchange and publisher in one impression. |
| [12.2 Billing Models and Core Metrics](./billing-and-metrics.md) | Convert a price per click to expected revenue per thousand impressions. |
| [12.3 Auction Mechanisms: From First-Price to Second-Price](./auction-mechanisms.md) | Use one set of bids to check GFP, GSP and VCG payments. |
| [12.4 Smart Bidding and Budget Control](./smart-bidding.md) | Compare win probability with the gain per win under a fixed budget. |
| [12.5 Bias and Calibration in Ad Systems](./bias-and-calibration.md) | Compare the mean predicted probability in a group with its observed click rate. |
| [12.6 Open-Loop and Closed-Loop Advertising](./open-closed-loop.md) | Identify conversions the platform can observe directly and those reported by another system. |
| [12.7 Online Allocation and Traffic Management](./online-allocation.md) | Allocate the same eligible impressions across two guaranteed contracts. |
| [12.8 Audience Targeting](./audience-targeting.md) | Separate page context, user attributes and joint conditions. |
| [12.9 Ad Retrieval and Semantic Recall](./ad-retrieval-semantic-recall.md) | Check eligibility before comparing retrieval scores. |
| [12.10 Data Processing and Trading](./data-processing-and-trading.md) | Document data sources, permitted uses and allowed outputs. |
| [12.11 Experiment Framework and Anti-Fraud](./experiment-and-antifraud.md) | Inspect experiment assignment, duplicate events and unusual traffic. |
| [12.12 Contract Advertising: Product Forms and Selling Models](./contract-advertising-products.md) | Compare a scheduled placement with guaranteed delivery to an audience. |
| [12.13 Feed and Native Advertising](./feed-native-ads.md) | Consider ad placement among organic items and repeated impressions. |

## What You'll Be Able to Do After This Part

Two equal-quality advertisers bid 4 and 3 yuan per click for a single slot. The reserve is 1 yuan. At a 2% click rate, what does the winner expect to spend per thousand impressions under first-price and second-price rules?

<details>
<summary>Check your reasoning</summary>

The higher bidder wins in both cases. Assume the payment does not affect click probability. A thousand impressions yield 20 expected clicks. At 4 yuan per click, expected first-price spend is 80 yuan. At 3 yuan per click, expected second-price spend is 60 yuan. This example uses a single slot and equal quality.

</details>

## Core Concepts

**Allocation and payment** are separate decisions. In the standard GSP example with equal quality, a common reserve and ordering by bid, the price per click in slot $i$ is $p_i=\max(r,b_{i+1})$. A quality-weighted ranking may require another pricing rule. VCG bases payment on the external effect on other participants.

**First-price bidding** pays bid $b$ for a win worth $v$. If losing yields zero, expected surplus is $\mathbb{E}[S] = (v-b) \cdot P(\text{win}\mid b)$. Lower bids may also reduce the probability of winning. A uniform pacing plan can use $r(t)=G\cdot t/T$ as a reference for cumulative spend.

**Online allocation** also handles guaranteed contracts. Section 12.7 recovers allocation rates from contract parameters using $x_{ia} = \max(0, \theta_a(1+\alpha_a-\beta_i))$. Distinguish $O(|A|)$ contract parameters from $O(|E|)$ eligible edges.

**Attribution** assigns credit for a conversion. A credible comparison group is needed to estimate incremental effects. Deduplication guards against double counting but cannot establish causality.

## Prerequisites

Begin with probabilities and expectations $E[\cdot]$. Review the pipeline in [1.1](../part1-introduction/recommender-system-basics.md) to connect candidates, scores and positions. Compare the mechanism design with [8.3](../part8-e2e/e2e-advertising.md).

## Tips for This Part

For pricing, read 12.2 to 12.4. If an ad never entered the shortlist, start with 12.8 and 12.9. For guaranteed delivery, examine the contract terms in 12.12 before working through the allocation in 12.7.

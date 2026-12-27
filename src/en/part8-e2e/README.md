<div class="part-banner">
<h1>Part 8 · Generative models for recommendations, search and ads</h1>
</div>

The same shoe can appear in a recommendation, a search result and an ad. For each request, identify the inputs, the generated output and the checks needed before displaying it.

![Where a cascade can lose information, use conflicting objectives or repeat work](../images/part8-mca-pain.svg)

## What This Part Covers

| Section | What to try |
| --- | --- |
| [8.1 End-to-End Generative Recommendation](./e2e-recommendation.md) | Trace a sequence of interactions through OneRec to an item ID. |
| [8.2 End-to-End Generative Search](./e2e-search.md) | Distinguish a query suggestion from OneSug and an item returned by OneSearch. |
| [8.3 End-to-End Generative Advertising](./e2e-advertising.md) | Locate the eligibility, bid and budget checks for an ad candidate. |

## What You'll Be Able to Do After This Part

A shopper searches for black running shoes in size 42. The first product is discontinued, the second comes only in size 40 and the third has size 42 in stock but has exhausted its ad budget. Which could appear in organic search? Which could be advertised?

<details>
<summary>Check your reasoning</summary>

Assume all three are black running shoes and all other requirements are met. The first two fail the purchase requirements. The third can appear in organic search. None of these three qualifies for the ad slot. A service can retrieve more items or return fewer results if its rules allow.

</details>

## Core Concepts

**End-to-end** tells you which steps share a learning objective. Identify whether the model emits a query, an item ID or a whole list. Stock levels, eligibility and budgets can change, so check them at serving time.

Record how many IDs the model generated and how many usable results remained after filtering and deduplication.

## Prerequisites

Practise looking up an item from its semantic ID in Part 6. For bids and payments in Section 8.3, see [the auction example in 12.3](../part12-computational-advertising/auction-mechanisms.md).

## Tips for This Part

Write one request on each of three sheets. Separate fields observed at training time from values that need a live lookup. Mark the column to recheck if stock has just changed.

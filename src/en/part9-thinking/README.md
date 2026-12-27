<div class="part-banner">
<h1>Part 9 · Checking the reasons behind a recommendation</h1>
</div>

Learn to separate what the reader did, what the article says and what the model inferred. This distinction lets you check the evidence for a recommendation.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [9.1 Aligning Collaborative & Linguistic Semantics](./semantic-alignment.md) | Compare neighbours found from content with those found from shared reading behaviour. |
| [9.2 Reasoning Frameworks](./reasoning-framework.md) | In OneRec-Think, distinguish the recommended item, the generated rationale and the evaluation signal. |
| [9.3 Autonomous Reasoning Exploration](./autonomous-reasoning.md) | Compare the training data, rewards and inference costs of RecZero and RecOne. |

## What You'll Be Able to Do After This Part

A reader saved two introductory Python articles and skipped an installation guide. The system suggests a loop exercise because “you have already mastered Python installation”. What does the log support?

<details>
<summary>Check your reasoning</summary>

The log shows two saves and a skip. The reader might have been on a phone where installation was inconvenient. Try “You saved two introductions to Python. This exercise uses loops to draw shapes.” Check the second sentence against the exercise itself.

</details>

## Core Concepts

**Collaborative signals** come from interactions across readers. **Content signals** come from titles, text and images. Two articles often read together could be a problem set and its solutions. Two articles on a similar topic could differ greatly in difficulty.

**Recommendation quality and explanation quality** need separate checks. Compare the claims in the text with the log and catalogue. Measure whether readers complete more tasks when they see the rationale.

## Prerequisites

Part 2 covers shared interactions and Part 6 covers semantic IDs. For a reinforcement learning example, identify the actions available to the model and how it receives a score.

## Tips for This Part

Replace a save with a quick scroll past the article and keep its contents fixed. Observe how the recommendation and its explanation change. This tests sensitivity to the input. It cannot establish that the generated text traces the internal decision process.

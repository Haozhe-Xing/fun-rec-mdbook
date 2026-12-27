<div class="part-banner">
<h1>Part 10 · Diffusion models for recommendation</h1>
</div>

Add known noise to a few numbers and inspect the conditions a denoiser can use to recover signal. Then compare three applications in recommendation, extending short histories, estimating missing features and generating candidate lists.

## What This Part Covers

| Section | What to try |
| --- | --- |
| [10.1 Diffusion Model Basics](./diffusion-basics.md) | Follow a DDPM forwards and backwards, recording what is known at each step. |
| [10.2 Diffusion for Data Augmentation](./diffusion-augmentation.md) | Use DiffuASR and Diff-MSR to trace the origin of extra training examples and protect the test split. |
| [10.3 Diffusion Applications in Recommendation](./diffusion-application.md) | Compare the output of AsymDiffRec for missing features with the lists produced by DMSG. |

## What You'll Be Able to Do After This Part

Training logs end on Friday. Saturday clicks are held out for testing. A model generates a few plausible earlier reads. Do they count as real clicks? Can the Saturday clicks guide the generation?

<details>
<summary>Check your reasoning</summary>

Keep the generated records marked as synthetic for the training experiment. Exclude them from real activity logs and test labels. Using Saturday clicks to generate extra history would leak future information into training.

</details>

## Core Concepts

**Forward diffusion** perturbs a sample according to a specified process. **Reverse denoising** learns to estimate a cleaner representation at a given noise level, using any available conditions. Several plausible samples can fit the same evidence. They cannot establish what a person actually did.

**Augmentation** changes the training set. **Candidate generation** changes what a request returns. Identify the inputs, outputs and time of each model call to distinguish the two.

## Prerequisites

Review vectors, means, variances and the normal distribution. Use a single number to practise applying the noise coefficients in Section 10.1.

## Tips for This Part

Keep the time split and evaluation set fixed. Train one model with the original data and another with augmented data. Compare hit rates for readers with short histories at the same candidate count.

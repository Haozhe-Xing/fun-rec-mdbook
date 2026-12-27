<div class="badge-row">
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">⏱️ ~40 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Large Language Model (LLM) Foundations

A reader opens A, B and C, then clicks D. A model can learn that D often follows this history. The IDs alone say little about whether the reader wants to revise tree traversal or try a new topic.

## 6.3.0 Three kinds of training data

![A sequence predicts D. A request to learn about trees has a demonstration. Two answers to the same question receive a preference.](../images/learning-targets.svg)

1. **Pretraining** can use existing sequences. Predict D from the earlier items.
2. **Supervised fine-tuning (SFT)** uses demonstrations. Given “I want to learn about trees”, an editor picks a suitable tutorial and explains where to begin.
3. **Preference alignment** can use comparisons. The reader prefers D to E for the same request. That judgment applies to this comparison.

Compare those learning goals to the diagram below. It starts with a pretrained model and shows one possible post-training recipe. After SFT, train a reward model (RM) on comparisons and use PPO to adjust the policy. DPO, later in this chapter, takes a different route.

![One post-training recipe uses supervised fine-tuning, a reward model and PPO.](../images/part6-3-three-stages.svg)

## 6.3.1 Pretraining and Instruction Tuning

### Pretraining: the Foundation of Language Ability

**Pre-training** is the first stage and the most compute-intensive. The goal is to learn general language representation and generation ability on **large-scale unlabeled text**, relying entirely on **self-supervised learning** (the data itself provides the signal; no manual annotation needed).

**Training objective: causal language modeling (CLM)**, also known as **Next Token Prediction**:

$$\mathcal{L}_{\text{CLM}}=-\sum_{i=1}^{n}\log p_\theta(x_i\mid x_{<i})$$

where $x_{<i}=(x_1,\dots,x_{i-1})$. By maximizing this likelihood, the model masters the statistical regularities of language, grammar, semantics, and even commonsense reasoning.

When model scale and data scale reach a certain level, **Scaling Laws** emerge: performance keeps improving with parameter count, data volume, and compute, and **Emergent Abilities** such as zero-shot/few-shot learning may even appear.

> Most modern LLMs use **Decoder-Only** architectures (GPT/LLaMA) — clean, efficient, and well-suited to large-scale training. Parameters range from billions to trillions (GPT-3 175B, PaLM 540B, LLaMA-2 7B–70B, GPT-4 estimated over 1T). Pretraining needs thousands to tens of thousands of GPUs/TPUs for weeks to months at extreme cost — so most teams fine-tune directly on open pretrained models (LLaMA, Mistral).

### Instruction Tuning: Following Instructions

A pretrained model only "completes text" — it does not "understand and execute instructions." **Instruction Tuning**, also called **Supervised Fine-Tuning (SFT)**, addresses "making the model understand task instructions and generate accordingly."

The core is constructing "instruction—input—output" triples, for example:

```
Instruction: Summarize the main content of the following passage.
Input: [a passage about the history of artificial intelligence]
Output: [Artificial intelligence started in the 1950s ... and has gone through several stages of development ...]
```

**Training objective: conditional language modeling loss**, computed only on the output portion:

$$\mathcal{L}_{\text{SFT}}=-\sum_{i=1}^{m}\log p_\theta(y_i\mid y_{<i},\boldsymbol{c})$$

Here $\boldsymbol{c}$ includes the instruction and input, and $y$ is the response. Only response positions contribute direct prediction losses. Attention still uses the prompt, so response errors can reach trainable parameters that processed it. SFT can update all parameters or a subset, as in LoRA.

---

## 6.3.2 Preference Alignment and From LLM to Recommendation

### Preference Alignment: RLHF and DPO

Even after instruction tuning, LLM outputs can still be insufficiently helpful, hallucinated, or unsafe. The root cause is that SFT only learns "how humans would answer," without optimizing "which answer is better." **Preference Alignment** makes outputs better match human values and preferences.

**RLHF (Reinforcement Learning from Human Feedback)** proceeds in three steps:

1. **Collect preference data**: for the same prompt, the model generates multiple outputs; human annotators rank them, yielding preference pairs $\mathcal{D}=\{(\boldsymbol{c},y_w,y_l)\}$ ($y_w$ chosen, $y_l$ rejected).
2. **Train the reward model (RM)**:

$$\mathcal{L}_{\text{RM}}=-\mathbb{E}_{(\boldsymbol{c},y_w,y_l)\sim\mathcal{D}}\left[\log\sigma\big(r_\phi(\boldsymbol{c},y_w)-r_\phi(\boldsymbol{c},y_l)\big)\right]$$

3. **Policy optimization (PPO)**: maximize the reward while constraining deviation from the reference model with KL divergence:

$$\mathcal{L}_{\text{RL}}=\mathbb{E}_{\boldsymbol{c},y\sim p_\theta}\big[r_\phi(\boldsymbol{c},y)\big]-\beta\,\mathbb{E}_{\boldsymbol{c}}\big[D_{\text{KL}}(p_\theta(\cdot\mid\boldsymbol{c})\|p_{\text{ref}}(\cdot\mid\boldsymbol{c}))\big]$$

![RLHF/PPO pipeline: preference data → reward model → policy optimization](../images/part6-3-rlhf-ppo.svg)

**DPO (Direct Preference Optimization)** is more concise: its core idea is that "the reward model can be represented implicitly by the policy model itself" — no explicit RM training and no reinforcement learning:

$$\mathcal{L}_{\text{DPO}}=-\mathbb{E}_{(\boldsymbol{c},y_w,y_l)\sim\mathcal{D}}\left[\log\sigma\left(\beta\log\frac{p_\theta(y_w\mid\boldsymbol{c})}{p_{\text{ref}}(y_w\mid\boldsymbol{c})}-\beta\log\frac{p_\theta(y_l\mid\boldsymbol{c})}{p_{\text{ref}}(y_l\mid\boldsymbol{c})}\right)\right]$$

DPO training resembles supervised learning — simple and stable, often matching or exceeding RLHF, and widely adopted recently.

### Mapping the Three-Stage Paradigm to Recommendation

The LLM's three stages provide a complete capability framework for recommendation, but each stage needs repositioning:

![Mapping the LLM three stages to generative recommendation](../images/part6-3-recommap.svg)

| LLM Stage | Recommendation Adaptation Direction | Core Challenge |
|----------|--------------|----------|
| Pretraining | User behavior sequence pretraining, multimodal content pretraining | How to represent items? How to balance language ability and recommendation ability? |
| Instruction tuning | Instructionalizing recommendation tasks, multi-task joint training | How to design recommendation instructions? How to handle ID-based items? |
| Preference alignment | Implicit feedback alignment, business metric optimization | How to construct preference data? How to balance multiple objectives? |

- **Pretraining**: the core is "letting the model master both language understanding and recommendation modeling." Overemphasizing language neglects collaborative signals; over-focusing on behavior weakens semantics — a balance is needed: for content items (news/video), language ability matters more; for collaboration-rich domains (e-commerce/music), behavior modeling matters more.
- **Instruction tuning**: the difficulty is that **items exist as IDs**, which are completely alien symbols to a language model. These IDs must be "translated" into semantic representations the model understands — this is exactly the core of **item tokenization**, the key bridge connecting traditional recommendation data and generative models (see Section 6.4).
- **Preference alignment**: recommendation feedback is mostly **implicit** (clicks, watch time, skips), and objectives are often **multi-dimensional** (CTR, retention, ecosystem health). Constructing effective preference signals from implicit feedback and balancing multiple metrics is subtler than in LLMs.

### Challenges Specific to Recommendation Scenarios

Beyond adapting the three stages, generative recommendation must face four families of challenges rarely seen in the LLM domain:

1. **Item tokenization**: natural language tokens carry semantics by construction; recommendation item IDs are abstract numbers, meaningless to the model. How to inject semantics and characterize similarity between IDs? — the core topic of Section 6.4.
2. **Collaborative signal fusion**: "users who bought A also buy B" cannot be obtained from textual descriptions; careful design is needed to inject collaborative signals into generative architectures.
3. **Cold start**: new items/new users lack interactions; generative models can leverage LLM semantic understanding to build capability quickly from content features, but the model must be trained to adaptively switch — "collaboration when interactions exist, content when they don't."
4. **Real-time constraints**: online services often must respond within tens of milliseconds; autoregressive token-by-token generation can take hundreds of milliseconds. Inference optimizations (quantization, KV Cache, speculative decoding) and system-level innovations (hybrid architectures, offline-online combination, caching) are needed.

> Generative recommendation is not "wrapping a language model around recommendation" — it is **reconceptualizing recommendation as a sequence generation problem** and deeply adapting to recommendation's unique characteristics. It borrows the successful LLM paradigm while creatively solving recommendation-specific challenges — this chain of knowledge is the foundation for later chapters (Scaling architectures, end-to-end generation, thinking recommenders, diffusion models).

---

## Common mistakes in 6.3

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Confusing loss masking with freezing | Assuming no gradient path through prompts | The mask selects prediction targets | Freezing controls which parameters can change |
| 2 | Assuming RLHF needs no reference model | Just maximize the reward directly | The model learns to "game" the reward model; quality degrades | Add a KL constraint toward $p_{\text{ref}}$ |
| 3 | Confusing RLHF and DPO complexity | "Both need a reward model" | DPO represents the reward implicitly; no explicit RM/RL needed | DPO training resembles supervised learning |
| 4 | Applying the LLM vocabulary to items directly | "Encode products with an off-the-shelf tokenizer" | Item IDs are alien symbols to an LLM | Item tokenization is required (see Section 6.4) |
| 5 | Ignoring multi-objective preference alignment in recommendation | "CTR as the reward is enough" | Implicit feedback + multiple objectives need careful construction | Handle multi-objectives and implicit signals explicitly |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Pretraining CLM | $\mathcal{L}_{\text{CLM}}=-\sum\log p(x_i\mid x_{<i})$ | The foundation of general generation ability; Scaling Law emergence |
| Instruction tuning SFT | Conditional language modeling; loss only on outputs | From "completion" to "following instructions" |
| RLHF | RM + PPO + KL constraint | Value alignment, but a complex pipeline |
| DPO | Implicit reward; resembles supervised training | Simple and stable; the recent mainstream |
| Recommendation mapping | Three stages → behavior pretraining / task instructionalization / implicit alignment | Each stage needs repositioning |
| Four challenges | Tokenization / collaboration / cold start / real-time | Determines whether research can reach production |

### Common questions

**Q1: Why is DPO simpler than RLHF yet often more effective?**
> A: DPO merges "training a reward model + reinforcement learning" into one step — the reward is represented implicitly by the ratio of policy to reference model, training looks like ordinary supervised learning, and it avoids RL's instability and the extra RM.

**Q2: Why is preference alignment harder in recommendation?**
> A: LLMs have explicit human preference rankings; recommendation feedback is mostly implicit behavior (clicks/skips), objectives are multi-dimensional and often conflict, so constructing the "what is better" signal is subtler.

**Q3: What do Scaling Laws mean for recommendation?**
> A: Like LLMs, generative recommendation models keep improving with parameters/data/compute — which supports the "stacking is scaling" claim of [6.2] and the later Scaling chapters.

### Connections to Later Chapters

- The Decoder-Only architecture of **6.2** (architectural foundations) is exactly the main architecture for LLM pretraining.
- **6.4** (Codebook Quantization) solves the "item tokenization" bridge problem raised repeatedly in this section.
- **8.x** (End-to-end Generation) implements the three-stage paradigm in recommendation training pipelines.
- **9.x** (Thinking Recommenders) deepens the combination of preference alignment and reasoning-style generation.

---

## Practice Problems

**Problem 6.3.1 — Scope of the SFT Loss** 🟢 Easy

For the instruction “Translate into English” and input “Bonjour le monde”, the answer has two tokens, `Hello` and `world`. Which positions contribute direct losses? Can parameters processing the instruction receive gradients?

<details>
<summary>Show solution</summary>

**Answer.** Compute $-\log p(y_i\mid y_{<i},\boldsymbol{c})$ for `Hello` and `world`. Masking skips direct prediction losses on the prompt. Its hidden states still affect the answer and can receive gradients. Freezing keeps selected parameters fixed. A stop-gradient operation cuts a backward path at a specific point. Masking alone does neither.

**Key points:**
- Conditional language modeling: conditions are fixed; the loss applies only to outputs.
- This is the key difference between SFT and pretraining CLM.

</details>

---

**Problem 6.3.2 — Reward Model Loss** 🟢 Easy

For a preference pair $(\boldsymbol{c},y_w,y_l)$, the reward model gives $r(y_w)=2.0,\; r(y_l)=0.5$. Compute the RM loss term $-\log\sigma(r(y_w)-r(y_l))$ and explain what it encourages.

<details>
<summary>Show solution</summary>

**Approach:** Substitute values.

$r(y_w)-r(y_l)=2.0-0.5=1.5$; $\sigma(1.5)=1/(1+e^{-1.5})\approx 0.818$; loss term $-\log\sigma(1.5)\approx 0.201413$.

**Answer:** This small loss (near 0) indicates the reward model already scores $y_w$ higher. The RM loss overall encourages "giving higher reward scores to better outputs," enabling the RM to automatically evaluate the quality of any output.

**Key points:**
- $\sigma$ compresses score differences into a probability.
- The RM learns "relative better/worse," not absolute scores.

</details>

---

**Problem 6.3.3 — RLHF vs. DPO** 🟡 Medium

Briefly describe the differences between RLHF and DPO on three aspects: "whether an explicit reward model is needed," "whether reinforcement learning is used," and "training stability."

<details>
<summary>Show solution</summary>

**Answer:**

| Dimension | RLHF | DPO |
|------|------|-----|
| Explicit reward model | Needed (train an RM separately) | Not needed (reward represented implicitly by the policy/reference ratio) |
| RL used | Uses PPO reinforcement learning | No — training resembles supervised learning |
| Training stability | Lower (RL is unstable, easy to game the RM) | Higher (no RL, no separate RM) |

**Key points:**
- DPO replaces RM + RL with the reference model $p_{\text{ref}}$.
- DPO has recently been favored for being simple, stable, and comparably effective.

</details>

---

**🏆 Challenge: Designing Preference Alignment for Recommendation**

A music app wants to optimize recommendations with preference alignment but has only implicit signals (play completion rate, favorites, skips). In about 150 words, explain: how would you construct preference pairs $(y_w,y_l)$ from implicit behavior? Which business objectives must be balanced (list at least 2)? And state the essential difference from LLMs' explicit rankings.

<details>
<summary>Hint</summary>

Construction: generate multiple candidate sequences for the same user and context, and define quality via implicit signals — e.g., $y_w$ with high completion rate and a favorite; $y_l$ with many skips / low completion. Objectives to balance: user retention, content ecosystem health (diversity/long tail). Essential difference: LLMs have explicit human rankings, while recommendation infers preferences from behavioral proxies — noisier, with often-conflicting multi-objectives requiring weighting, not a plain "good/bad binary classification."

</details>

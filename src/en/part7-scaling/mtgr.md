<div class="badge-row">
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">⏱️ ~50 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# MTGR: Hybrid Paradigm Modeling

> You have read [7.2 Generative Ranking](./generative-ranking.md). This chapter picks up its closing soul-searching question — is the efficiency advantage of user-granularity modeling necessarily bound to the fully generative formulation? MTGR answers no with a "hybrid paradigm".

HSTU proved recommendation can follow the Scaling Law, and GenRank revealed that the essence of generative modeling is autoregression rather than the training paradigm. Both evolved toward "purity": unified sequence modeling replaces fragmented feature engineering, and an end-to-end Transformer replaces heterogeneous modules.

But this purity has a price.

In HSTU/GenRank, to achieve full behavior-sequence modeling, predicting user behavior on a candidate **cannot use any candidate-dependent cross features**. These are hard-won lessons from years of industry iteration — "the user's historical CTR on this category", "the user's preference for this kind of content at this hour", "how well the item matches the user's profile" — precisely capturing fine-grained user-candidate interactions.

The Meituan team discovered a stark fact: **removing cross features causes a significant performance drop, and even substantially increasing model scale cannot make up for it**. This raises the fundamental question: can the user-granularity modeling paradigm of generative recommendation be combined with the feature engineering experience of traditional DLRMs?

**MTGR (Meituan Generative Recommendation)** answers yes. Its core contribution is not faster training or lower latency, but a **hybrid paradigm**: retaining the efficiency of user-granularity aggregation while supporting target-aware discriminative modeling.

---

## 7.3.0 Rethinking the Paradigm: Generative vs Discriminative

### The Fundamental Assumption of HSTU/GenRank

Both adopt interleaved modeling $[\Phi_0, a_0, \Phi_1, a_1, \ldots]$, with the joint distribution decomposed as $p(\Phi_0)\cdot p(a_0|\Phi_0)\cdot p(\Phi_1|\Phi_0,a_0)\cdots$. The ranking task corresponds to $p(a_i | \Phi_0, a_0, \ldots, \Phi_i)$ — which looks target-aware, because the model sees the candidate $\Phi_i$.

The problem is: **the candidate $\Phi_i$ is part of the sequence, on equal footing with the historical behavior $a_{i-1}$**. Under autoregressive training, the prediction at position $i$ can only depend on positions $0$ through $i-1$. But cross features often need to "cross over" this ordering — they require simultaneously looking at some historical statistic of the user (e.g., "average dwell time on tech content") and the current candidate's attributes ("this is a tech video") before computing the interaction. Under a purely generative scheme this crossing is forbidden: if $\Phi_i$'s representation were allowed to depend on "the user's historical preference for this candidate's category", causality would break — because that feature has effectively "seen the future" (it was computed against the current candidate $\Phi_i$).

GenRank's action-oriented compresses sequence length but does not change this fundamental restriction; strict temporal ordering is still preserved.

Meituan's ablation gives a clear answer: **after removing cross features, even the largest-scale generative model degrades to worse than a mid-scale traditional DLRM**. This is a gap scaling cannot fill — it is missing information, not missing capacity.

### The Essence of Discriminative Ranking

Why are cross features so critical? Look at the nature of the ranking task: the input is the user's history plus a set of candidates, and the task is to predict a behavioral propensity (click, dwell, conversion) for each candidate. This is a classic **discriminative task**: given input $x$ (history + candidate), predict label $y$ (behavior).

The traditional DLRM formulates it as $p(a | u, i)$, where $u$ is the user representation and $i$ is the item representation. The key point: **the user representation $u$ may depend on the candidate item $i$**. For example, "the user's average CTR on tech content" is only meaningful when the candidate is a tech item — this is a $u\times i$ interaction, second-order or even higher. Many important signals come from "conditional statistics" (the user's historical behavior on this kind of content at this hour, this creator's content's appeal to this kind of user), which require simultaneously observing a subset of user history and candidate attributes before computing the statistic — hard to express naturally in a generative fashion.

Probabilistically, the discriminative approach cares about the conditional distribution $p(a | \text{history}, \text{candidate})$ and need not model the full joint $p(\text{history}, \text{candidate}, a)$. The generative approach derives the conditional from a factorized joint, at extra cost: it must model $p(\text{candidate} | \text{history})$ — even when that is not what we actually care about.

### MTGR's Core Insight

**The efficiency gain of user-granularity modeling comes essentially from sample aggregation and computation reuse — it does not require full generative modeling.**

---

## 7.3.1 MTGR's Hybrid Paradigm

MTGR proposes a scheme that sounds contradictory but is in fact clever: **use the architecture of a generative model (Transformer + user-granularity aggregation) while keeping a discriminative modeling objective**.

Concretely, the data organization aggregates multiple candidates of the same user into one sample:

$$[\text{User}, \text{Seq}, \text{RealTime}, [\text{Cross}_1, \text{Item}_1], [\text{Cross}_2, \text{Item}_2], \ldots]$$

The key differences:

- The **history part** (User, Seq, RealTime) matches HSTU/GenRank — the user's full behavior sequence
- The **candidate part** (Cross, Item) is no longer a continuation of history but the prediction target; each candidate's representation directly contains cross features

This breaks the strict "content–action alternating" temporal structure, admitting: at the ranking stage, candidates are given inputs, not intermediate states to be generated. Therefore targeted features can be constructed for each candidate (including cross features that depend on historical statistics and candidate attributes).

![MTGR data organization: history sequence + multi-candidate aggregation; candidate tokens contain cross features](../images/part7-mtgr-data-arrangement.svg)

User/sequence/real-time tokens encode the history; multiple candidate tokens each fuse item features and cross features (such as ctr, pv) and are processed in parallel. Including cross features in the candidate part is MTGR's key advantage over pure generative approaches.

Meaning of each token: User tokens (static attributes like age, gender, city); Sequence tokens (long-term behavior sequence); RealTime tokens (recent interactions); Candidate tokens (one per candidate, fusing item + cross features).

Encode history once and process $m$ candidates in parallel. Counting one position per candidate and dense attention entries gives $O((n+m)^2)$ work. A baseline that independently recomputes a length-$n$ history for every candidate costs about $O(mn^2)$. A baseline that already shares history offers less room for savings. MTGR predicts actions and computes losses at candidate positions, allowing user–candidate cross features as input.

> MTGR's philosophy is **separating means from ends**. The generative architecture (Transformer + sequence modeling) is a powerful representational means, but it need not serve a generative objective; user-granularity aggregation is an efficient computational organization, but it need not require a fully causal sequence. The hybrid paradigm retains efficiency while restoring the flexibility of discriminative modeling.

---

## 7.3.2 Architectural Innovation 1: Mapping Features to Tokens

Problems appear when introducing cross features into a unified framework. Consider 3 candidates:

- Candidate 1: tech video; the user's historical CTR on tech is 0.8
- Candidate 2: food video; the user's historical CTR on food is 0.3
- Candidate 3: tech video; the user's historical CTR on tech is 0.8

Candidates 1 and 3 share identical cross features but are distinct candidates that should be scored independently. MTGR constructs an independent token for each candidate, fusing:

1. The item's intrinsic features (ID, category, tags, duration)
2. Cross features (the user's historical CTR on this category, preference at this hour)
3. Position and temporal information (list position, exposure time)

Formally, for candidate $i$:

$$\text{CandidateToken}_i = \text{MLP}(\text{Concat}(\text{Emb}(\text{Item}_i), \text{Emb}(\text{Cross}_i)))$$

The key decision: **cross features are treated as part of the candidate representation, not as part of the history sequence**. Even though candidates 1 and 3 share the same cross features, two independent tokens are still generated (because other dimensions like item ID and title differ).

Token generation for the user-history part is straightforward: User tokens (one per attribute), Sequence tokens (one per historical item), RealTime tokens (one per recent interaction) — all "pure", depending on no candidate, encoding only history.

This asymmetric token organization creates a problem: **different token types live in different semantic spaces**. User tokens encode demographics, Sequence tokens encode behavior patterns, Candidate tokens encode item + cross features. Processing them directly with a unified Transformer makes tokens from different semantic spaces interfere with one another.

---

## 7.3.3 Architectural Innovation 2: Group Layer Normalization

Two tokens arrive at a Transformer. The first represents a user and has features $(1,3)$. The second represents a candidate and has features $(10,30)$. With `LayerNorm(2)`, what happens to the first token if we change 30 to 300?

Its normalised values stay the same. LayerNorm takes the mean and variance **across the two features of each token**. The first token has mean 2 and variance 1. The candidate has mean 20 and variance 100 before the edit. Ignoring the small stabiliser, both originally give $(-1,1)$ before the affine step.

What do they share? In a single LayerNorm layer, both rows use the same learned scale $\gamma$ and shift $\beta$. MTGR gives different types of tokens their own sets of parameters. In a simplified four-group example, the types are

- Group 1: User tokens
- Group 2: Sequence tokens
- Group 3: RealTime tokens
- Group 4: Candidate tokens

Let $g(i)$ be the type of token $i$. One way to write this operation is

$$\text{GLN}(x_i) = \frac{x_i-\mu_i}{\sqrt{\sigma_i^2+\epsilon}}\odot \gamma_{g(i)}+\beta_{g(i)}$$

The subscript on $\mu_i$ refers to a row. The one on $\gamma_{g(i)}$ selects the parameters for its type. For example, scaling $(-1,1)$ by $(2,1)$ gives $(-2,1)$ at zero shift. Another type could keep both scales at 1.

![Shared scale and shift on the left, separate parameter sets by token type on the right.](../images/part7-mtgr-gln.svg)

See [MTGR, section 4.2](https://arxiv.org/html/2505.18654v1#S4.SS2) and the [implementation notes from Meituan](https://tech.meituan.com/2025/05/19/Meituan-Generative-Recommendation.html).

---

## 7.3.4 Architectural Innovation 3: Dynamic Masking

Transformer self-attention allows arbitrary token interaction, but sequence modeling usually requires restrictions for causality. HSTU/GenRank use a causal mask (lower triangle). But under MTGR's hybrid paradigm the causal mask no longer applies — the token sequence is not organized strictly by time.

Recall MTGR's organization: $[\text{User}, \text{Seq}, \text{RealTime}, \text{Cand}_1, \ldots, \text{Cand}_m]$. User is static, Seq is already time-ordered, RealTime is recent (and may overlap the candidates' exposure times), Candidates are parallel (and should not see each other, since in real exposure the user views one item at a time). A naive causal mask runs into problems: Cand$_2$ would see Cand$_1$, but in training the candidates were exposed at different times and at inference they must be scored simultaneously — visibility between candidates makes no sense.

The thornier issue is handling RealTime. RealTime records interactions in a recent window (say, the last hour). If multiple exposures across a day are aggregated, RealTime may contain interactions that happened after some candidate's exposure — causing **information leakage**. For example: 12:00 sees candidate A (clicked), 12:30 sees candidate B (not clicked), 13:00 sees candidate C (clicked). In aggregated training, RealTime contains the 13:00 click, but when predicting candidate B at 12:30 the model should not see it.

MTGR's **Dynamic Masking** solves this with fine-grained visibility control, defined by three rules:

**Rule 1: Static sequences are visible to all tokens** — User and Seq come from history before the aggregation window, and any candidate may attend to them (long-term history is meaningful for all candidates). In the mask matrix, the User/Seq columns are all 1s.

**Rule 2: Dynamic sequences follow causality** — RealTime tokens' timestamps may fall inside the aggregation window, ordered relative to candidate exposures. RT$_i$'s visibility to RT$_j$ depends on timestamps ($t_i<t_j$ means visible); RT$_i$'s visibility to Cand$_k$ also follows timestamps (visible if $t_i <$ Cand$_k$'s exposure time). In the mask, RealTime is causal among itself (lower triangle), and toward Candidates it is decided dynamically by actual timestamps.

**Rule 3: Candidates are mutually independent** — Cand$_i$ is invisible to Cand$_j$ ($j\neq i$), guaranteeing independent scores. In the mask, the Candidate blocks form a diagonal mask (only the diagonal is 1).

![MTGR's Dynamic Masking: static fully visible, dynamic causal by timestamp, candidates diagonally masked](../images/part7-mtgr-dynamic-mask.svg)

White means visible, gray invisible: the user-feature and history-sequence columns are fully white (globally visible); the real-time sequence is partially triangular by timestamp (causal); candidates are visible only on the diagonal (independent).

This mask is not fixed in advance but **generated dynamically** from the actual timestamps of each sample's tokens — hence the name "Dynamic Masking". It prevents information leakage: in training it stops the model from learning spurious causality; at inference it lets all candidates of a request be processed in parallel (RealTime contains only pre-request interactions, and candidates are mutually independent), preserving computational efficiency. Dynamic Masking is the final piece of the hybrid paradigm, letting one Transformer handle both causal sequences (history) and non-causal targets (candidate scoring), striking the balance between flexibility and correctness.

> MTGR does not chase the fastest training but **compatibility** — using the generative architecture's computation reuse (user-level aggregation, $O((n+m)^2)$) to buy back the discriminative flexibility of cross features. GLN and Dynamic Masking are the two key techniques that let heterogeneous tokens coexist in one Transformer: the former resolves semantic-space conflicts, the latter temporal/independence conflicts.

---

## Common mistakes in 7.3

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Assuming scale can compensate for cross features | "Remove cross features and scale up the model to make it up" | Meituan's experiments: the largest generative model still loses to a mid-size DLRM | Cross features are missing information, not missing capacity |
| 2 | Treating MTGR as purely generative | "MTGR is just HSTU plus features" | MTGR computes loss only at candidate positions — a discriminative objective | It is a hybrid paradigm: generative architecture + discriminative objective |
| 3 | Stuffing cross features into the history sequence | "Use ctr as a sequence token" | It breaks causality (the feature has "seen the future") | Cross features belong to candidate tokens, not history |
| 4 | Confusing shared parameters with shared statistics | Both rows use the same layer | An edit to one row is predicted to change the other | Check the normalised axis and then the parameter index |
| 5 | Keeping the causal mask in a hybrid paradigm | "Order the candidates and causal just works" | Leakage between candidates, and RealTime leaks across exposures | Use Dynamic Masking generated dynamically by timestamp |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| The cost of the generative approach | Pure generative forbids candidate cross features; the performance gap cannot be closed | Motivates the hybrid paradigm |
| Essence of the discriminative approach | $p(a\|u,i)$, where $u$ may depend on $i$ | Cross features are conditional statistics, hard to express generatively |
| Hybrid paradigm | Generative architecture + discriminative objective; candidates carry cross features | Efficiency and flexibility at once |
| Group LayerNorm | Learn a scale and shift for each group | Each type can adjust the same feature differently |
| Dynamic Masking | Static fully visible / dynamic causal by timestamp / candidates diagonal | Resolves leakage and independence |

### Common questions

**Q1: What is the single most essential difference between MTGR and HSTU?**
> A: HSTU is purely generative (modeling the full joint distribution of the behavior sequence, autoregressive); MTGR is a hybrid paradigm — a generative architecture doing discriminative ranking, computing loss only at candidate positions, with candidate tokens allowed to carry cross features. In one sentence: HSTU generates behavior sequences; MTGR discriminates candidate behaviors.

**Q2: Why can't cross features go into the history sequence?**
> A: Cross features (like "the user's historical preference for this candidate's category") are computed against the current candidate; putting them in the sequence lets history "see the future" candidate and breaks causality. MTGR makes them part of the candidate token, decoupled from history.

**Q3: How much extra compute does GLN cost over standard LayerNorm?**
> For hidden width $d$, scale and shift take $2d$ parameters. Four separate sets take $8d$. Each token still uses only one set. The effect on speed depends on how tokens are grouped in memory.

### Connections to Later Chapters

- **7.2 (Generative Ranking)** — this chapter directly answers its closing question: the efficiency advantage need not be bound to the fully generative formulation.
- **7.4 (RankMixer)** — also handles heterogeneous features, but takes the hardware-aware route (Token Mixing + Per-Token FFN); compare it with GLN's approach.
- **3.2 (Feature Crossing)** — the cross features of FM/DCN are exactly the "discriminative experience" MTGR wants to keep; this chapter is its return in the generative era.

---

## Practice Problems

**Problem 7.3.1 — Paradigm Identification** 🟢 Easy

Determine whether each statement is closer to HSTU/GenRank (purely generative) or MTGR (hybrid paradigm):
- (a) Loss is computed at candidate positions, and candidate tokens contain "the user's historical CTR on this category"
- (b) The joint distribution of the full behavior sequence $[\Phi_0,a_0,\ldots]$ is modeled with autoregressive prediction

<details>
<summary>Show solution</summary>

**Approach:** Grasp "is the objective discriminative at candidate positions + are cross features present".

- (a) **MTGR**: candidates carry cross features and loss is computed only at candidates — a discriminative objective.
- (b) **HSTU/GenRank**: purely generative joint-distribution modeling + autoregression.

**Key points:**
- Hybrid paradigm = generative architecture + discriminative objective.
- The presence of cross features is MTGR's signature.

</details>

---

**Problem 7.3.2 — Complexity Comparison** 🟢 Easy

Take $n=1000$ history tokens and $m=200$ candidates. Compare a naive baseline recomputing history per candidate ($mn^2$) with aggregation ($(n+m)^2$). What is the ratio of estimated work?

<details>
<summary>Show solution</summary>

**Approach:** Substitute and estimate.

- Independent recomputation: $m\cdot n^2 = 200 \times 10^6 = 2\times10^8$.
- MTGR: $(n+m)^2 = 1200^2 = 1.44\times10^6$.
- The ratio is $\approx 2\times10^8 / 1.44\times10^6 \approx 139$x. This baseline recomputes history for each candidate. Recompute the comparison with M-FALCON (7.1), a shared cache or batching. The ratio of 139 compares estimated work and gives no measured speedup.

**Key points:**
- User-granularity aggregation encodes history once, with candidates in parallel.
- This is the source of MTGR's retained efficiency.

</details>

---

**Problem 7.3.3 — GLN Motivation** 🟡 Medium

Two groups use scales $(1,2)$ and $(2,1)$ with zero shifts. Both receive $(-1,1)$ after standardisation. What do they output? Does changing the candidate token affect the user token in this step?

<details>
<summary>Show solution</summary>

Multiply coordinate by coordinate. The first output is $(-1,2)$ and the second is $(-2,1)$. The normalisation acts independently on each row. Changing the candidate can influence other rows in a later attention layer if the mask permits it.

</details>

---

**Problem 7.3.4 — Dynamic Masking Rules** 🔴 Hard

Design a Dynamic Masking rule for the following scenario: the user clicks candidate A at 12:00 (clicked), sees candidate B at 12:30 (not clicked), and clicks candidate C at 13:00 (clicked); all three are aggregated into one training sample, and RealTime contains the 13:00 click. When predicting candidate B (exposed at 12:30), should RT (13:00) be visible? Why?

<details>
<summary>Show solution</summary>

**Approach:** Apply Rule 2 (dynamic sequences are causal by timestamp).

It should not be visible. RT's (13:00) timestamp is later than candidate B's exposure time (12:30). Under Rule 2, "RT$_i$ is visible to Cand$_k$ if and only if $t_i <$ Cand$_k$'s exposure time"; since 13:00 > 12:30, it is masked. Otherwise the model peeks at behaviors after B, causing **information leakage** and learning spurious causality.

Apply the same cutoff to the [Part 1 snapshot](../part1-introduction/feature-embedding-basics.md). Filter history, ratings and the catalog before computing features. Masking a future vector cannot undo leakage in a precomputed mean.

**Key points:**
- Dynamic Masking is generated dynamically from actual timestamps to prevent leakage.
- Candidates (A/B/C) are mutually independent (Rule 3), mutually invisible.

</details>

---

**🏆 Challenge: Hybrid Paradigm Design**

A business has strong cross features (e.g., three-way "user × hour × category" statistics) but wants to borrow the user-level aggregation speedup of the generative architecture. Within 150 words, describe how you would design the token organization and mask following MTGR's approach, and name the two architectural innovations you must keep.

<details>
<summary>Hint</summary>

Token organization: history (User/Seq/RT) + multiple candidates (each fusing the three-way cross features) aggregated together. Mask: static sequence fully visible; RealTime causal by timestamp; candidates diagonally masked (Dynamic Masking). Must keep: Group LayerNorm (no conflicts among heterogeneous tokens) + Dynamic Masking (prevents leakage / preserves independence). These correspond exactly to MTGR's two core architectural innovations.

</details>

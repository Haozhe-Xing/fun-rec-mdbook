<div class="badge-row">
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">⏱️ ~30 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Cold Start

> Review collaborative filtering and the two-tower model in [Part 2](../part2-retrieval/README.md). [Section 5.1](./debiasing.md) explains why popular videos tend to get more exposure.

A documentary has just arrived in the catalogue and has no views. Lin has just signed up and finished three hiking clips. What would make it hard to recommend this film to her?

For the film, there is no audience yet, so a list of films watched by the same people would be empty. For Lin, three views suggest an interest in hiking but give little evidence about her taste for long documentaries. The first gap concerns the **item**. The second concerns the **user**.

After reading this chapter, you will be able to:

- **Distinguish** the fundamental difference between content cold start and user cold start
- **Explain** how CB2CF estimates the position of a new item in a collaborative embedding space.
- **Write down** MetaEmbedding's two-stage meta-loss and understand that it optimizes "learnability" rather than a fixed vector
- **Explain** MeLU's parameter separation and POSO's "personalization submergence" insight, and compare the two
- Work through 4 tiered practice problems to consolidate the engineering and math intuition for cold start

---

## 5.2.0 The Two Faces of Cold Start

Start with the missing evidence, then list what you can still use.

| Type | What's Missing | Typical Failure | Solution Intuition |
|------|---------|----------|-----------|
| 🎬 Content cold start | New items lack user interactions | Collaborative filtering cannot compute similarity for them | **Borrow content**: map attributes onto existing representations |
| User cold start | Few actions from a new user | Rankings lean heavily on overall popularity | Ask about interests, use the current session and adapt to feedback |

We take each in turn.

---

## 5.2.1 Content Cold Start: Letting New Items "Borrow" Collaborative Quality

Collaborative filtering uncovers complex implicit associations but is helpless with new items; content-based methods handle new items but often capture only surface similarity. The ideal is: **new items also get collaborative-filtering-grade representations** — exactly the goal of CB2CF and MetaEmbedding.

### CB2CF: From Content Features to Collaborative Representations

The core idea of **CB2CF (Content-Based to Collaborative Filtering)** is to learn a **mapping function** $f: \mathcal{C} \rightarrow \mathcal{V}$ that maps an item's content features $c_i$ directly into the collaborative-filtering embedding space, yielding $\hat{v}_i = f(c_i)$.

![CB2CF maps a content encoding through a mapping network to a collaborative representation](../images/part5-coldstart-cb2cf.svg)

For items that have both a content description and rich interactions, we hold both their content vector and their CF embedding. CB2CF uses a deep network to learn the nonlinear mapping between the two representations, so a new item obtains a semantically consistent CF representation **from content alone**. Its multi-view architecture has three modules:

- **Content Encoder**: encodes multimodal content (text, images, categories) into a unified content vector. CNNs for images, RNN/Transformer for text.
- **Mapping Network**: the core — stacked fully-connected layers that learn the nonlinear map from content space to CF embedding space, capturing complex content–preference associations.
- **Constraint Optimization module**: uses a **cosine-similarity constraint** to keep the mapped representation semantically consistent with the true CF embedding, guaranteeing the mapping is valid.

**Where do collaborative vectors come from?** For items with interactions, CF vectors can be produced in several ways: matrix factorization $R \approx UV^T$, where item $i$'s vector is row $i$ of $V$, $v_i$; the item-tower output of a two-tower retrieval model; or deep methods like NCF and autoencoders. Once CB2CF has learned $f$, a new item's content $c_i$ passes through $f$ to yield $\hat{v}_i$.

### The Translator

> Think of CB2CF as a **translator**. CF embeddings are the system's internal lingua franca; established items all speak it. A new item only speaks "content-ese" (text/images). The translator $f$ has learned to render content-ese into CF-ese, so even though the new item has never made friends (no interactions), the system understands it the moment it speaks and folds it into the collaborative network.

> CB2CF's strength is **directness** — one mapping and a new item instantly holds a CF-grade representation that plugs into existing retrieval/ranking. Its limits: the mapping's quality ceiling is bounded by how transferable "content → CF" is; if content correlates weakly with collaborative signal, the translation distorts. It also assumes existing items' CF vectors are trustworthy (you need a good CF model first).

### MetaEmbedding: Meta-Learning "Smart" Initial Embeddings

CB2CF solves "new items can't get a CF representation", but another difficulty remains: even with an initial vector, traditional **random initialization** makes new items perform poorly early on and need lots of interactions to converge.

**MetaEmbedding** applies **meta-learning** to generate embeddings for new items that are both initially high-quality and quick to adapt. It optimizes the generator by simulating each item's full journey "from cold start to warmed up".

Algorithm inputs: a pretrained base model $f_\theta$, an item set $\mathcal{I}$, meta-loss weight $\alpha$, and step sizes $a, b$. For each sampled item $i$:

**Initial embedding generation stage**: the generator produces the initial vector

$$\phi_{[i]}^{\text{init}} = h_w(\boldsymbol{u}_{[i]})$$

where $\boldsymbol{u}_{[i]}$ is item $i$'s features and $h_w$ is the generator with parameters $w$. Then sample two batches of $K$ samples each: $\mathcal{D}_{[i]}^a$ and $\mathcal{D}_{[i]}^b$.

**Gradient adaptation and evaluation stage**: compute the loss on the first batch and take one gradient-adaptation step, simulating "after a few interactions":

$$\phi_{[i]}' = \phi_{[i]}^{\text{init}} - a \cdot \frac{\partial l_a(\phi_{[i]}^{\text{init}})}{\partial \phi_{[i]}^{\text{init}}}$$

Then evaluate the adapted loss $l_b(\phi_{[i]}')$ on the second batch.

![MetaEmbedding's two stages: initial generation and gradient-adaptation evaluation](../images/part5-coldstart-meta.svg)

The key is the **meta-loss** balancing two objectives:

$$l_{\text{meta},i} = \alpha l_a(\phi_{[i]}^{\text{init}}) + (1-\alpha) l_b(\phi_{[i]}')$$

Finally, update the generator with the meta-losses of all sampled items:

$$w \leftarrow w - b \sum_{i} \frac{\partial l_{\text{meta},i}}{\partial w}$$

> MetaEmbedding optimizes an embedding's **"learnability", not the embedding itself**. By repeatedly rehearsing "initialize → adapt → evaluate" on established items, it learns to give new items a "smart starting point" — one that converges to a high-quality representation after only a few real interactions.

### Teaching "How to Learn" Instead of "Memorizing Answers"

> MetaEmbedding is like a coach who doesn't hand a rookie the match answers, but trains him in **"how to warm up before going on court and how to adjust through the first few plays"**. When the real match comes, he hits his stride after just a few real exchanges. $\alpha$ weighs "is the opening stance good" against "how strong is he after fine-tuning".

---

## 5.2.2 User Cold Start: Fast Personalization for New Users

On her first visit, Lin can choose “outdoors” as an interest. If she skips that step, the app can still use language, the current page or a popular list. Once she finishes a hiking clip with known neighbors, ItemCF can use that clip as a seed. A single action is weak evidence. Try a few related candidates and observe whether she watches or skips them.

### MeLU: Learning Each User as a Separate Task

**MeLU (Meta-Learned User preference estimator)** treats each user's preference learning as an independent task, and uses **MAML (Model-Agnostic Meta-Learning)** to train a model that adapts quickly to new users. MAML's essence is "learning how to learn" — rather than being optimal on one task, it learns a **good initialization** such that a few samples suffice to adapt to a new task.

MeLU uses two tiers of parameters:

- $\theta_1$ governs the **embedding parameters** for users and items (shared by all users)
- $\theta_2$ holds the parameters of the model's core **decision network** (adapts quickly to each individual)

Training strictly follows MAML's two loops:

1. **Inner-loop adaptation**: for each user $i$, compute gradients from their interaction history and update locally: $\theta_2^i \leftarrow \theta_2^i - \alpha \nabla_{\theta_2^i} \mathcal{L}_i'(f_{\theta_1,\theta_2^i})$.
2. **Outer-loop meta-update**: using all users' adapted parameters, update both sets of global parameters simultaneously:

$$\theta_1 \leftarrow \theta_1 - \beta \sum_{i \in B} \nabla_{\theta_1} \mathcal{L}_i'(f_{\theta_1,\theta_2^i}), \quad \theta_2 \leftarrow \theta_2 - \beta \sum_{i \in B} \nabla_{\theta_2} \mathcal{L}_i'(f_{\theta_1,\theta_2^i})$$

MeLU's innovation is **parameter separation**: $\theta_1$ learns shared general representations while $\theta_2$ specializes in fast per-user adaptation. This retains representation capacity while personalizing quickly for new users. MeLU also proposes an **evidence candidate selection** strategy that picks the set of items most discriminative of user preferences for cold-start evaluation.

> MeLU's advantage is theoretical elegance — a new user gets personalized after a few gradient steps, no retraining from scratch. The costs: MAML's **second-order gradients** are computationally heavy, and it relies on the assumption that users' tasks are identically distributed; when new and old users' behavior distributions differ hugely, fast adaptation alone may not suffice.

### POSO: Fighting "Personalization Submergence" with Segmented Submodules

[POSO](https://arxiv.org/abs/2108.04690) addresses a problem that an overall average can hide. Suppose returning users account for 95 of every 100 training examples. A model can do well overall even if it makes little use of the new-user flag. Measure prediction errors for new users separately.

![POSO uses population-specific submodules and gating to avoid personalization submergence](../images/part5-coldstart-poso.svg)

Here is a simplified gating model for practicing the idea. Each of $K$ submodules computes $f_i(x)=\sigma(W_i x+b_i)$. A gate reads features $x^{pc}$ such as account age and activity. In this exercise we use softmax so that the weights sum to one.

$$\hat{y} = \sum_{i=1}^K g_i(x^{pc}) \cdot f_i(x)$$

Read the sum closely. Two submodules can contribute to the same prediction. The gate learns their weights. Similar gates can be used in attention and multi-task models.

- **POSO-MHA**: extends to $K$ groups of attention heads, each with dedicated $Q/K/V$ transforms, concatenated and aggregated within each group; gating selects group weights by user features.
- **POSO-MMoE**: $E$ shared experts at the bottom + $K$ expert groups at the top ($M$ experts per group), stacking **task gating** and **personalized gating** for dual personalization at both the task level and the user-segment level.

### What changes when the gate changes?

Two modules score the film 0.8 and 0.3. With weights (0.7, 0.3), the result is 0.7 × 0.8 + 0.3 × 0.3 = **0.65**. Switching to (0.2, 0.8) lowers the score to **0.40**. Which weights give exactly 0.50?

The answer is (0.4, 0.6). If both groups receive nearly identical weights, the gate may be doing little to distinguish them. When comparing against [MeLU](https://arxiv.org/abs/1908.00413), report results with zero, one and three observations separately.

---

## Common mistakes in 5.2

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Randomly initializing new-item embeddings | A new item enters the model with a random vector | Poor early performance; needs many interactions to converge | Use MetaEmbedding to generate a smart starting point |
| 2 | Mistaking content similarity for collaborative similarity | CB2CF relies only on text similarity | Surface similarity ≠ behavioral collaboration; the mapping distorts | Use constraint optimization to keep semantics consistent |
| 3 | Assuming MAML always beats structural design | Reaching for MeLU reflexively for user cold start | Insufficient adaptation when behavior distributions differ, plus heavy second-order gradients | Prefer POSO's structural split under imbalance |
| 4 | Checking only the overall score | Adding a new-user flag | Errors for a small group can be hard to see | Compare group errors and gate weights |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Content cold start | New items lack interactions; CF fails | Borrow content mappings to obtain CF representations |
| CB2CF | Estimate a collaborative vector from content | Check the estimate on items with known histories |
| MetaEmbedding | Two-stage meta-loss optimizing "learnability" | Generates initial vectors that adapt quickly |
| User cold start | Little evidence about preferences | Use context or explicit choices, then adapt to feedback |
| MeLU / POSO | Meta-learned adaptation / segmented submodules against submergence | Two complementary user cold-start approaches |

### Common questions

**Q1: Do CB2CF and MetaEmbedding solve the same problem?**
> CB2CF predicts an existing collaborative representation from content. MetaEmbedding learns to produce a starting vector that can perform well after a few updates. Compare them on the same new items both before and after feedback.

**Q2. Does a gate guarantee better recommendations for new users?**
> A gate that always produces the same weights makes no adjustment across groups. Compare it against a model with only the flag and report the new-user results separately.

**Q3: How to choose between MeLU and POSO?**
> A: If user behavior patterns are similar and few samples suffice to adapt → MeLU; if new/old user distributions differ greatly and features are easily submerged → POSO. They can also be combined.

### Connections to Later Chapters

- **5.1** (debiasing): long-tail new items get little exposure and are easily drowned by popularity bias; cold start and debiasing must work in concert.
- **5.3** (generative): semantic IDs let new items be recommended without any behavior, easing content cold start at the representation level.
- **Part 2 Retrieval** (Ch2.x): the CF representations produced by CB2CF plug directly into two-tower/vector retrieval.

---

## Practice Problems

**Problem 5.2.1 — Distinguishing Cold-Start Types** 🟢 Easy

Is each scenario below content cold start or user cold start?
- (a) A newly launched documentary with no play records needs to be retrieved.
- (b) A freshly registered user has tapped only 3 videos, yet the system keeps recommending popular content.
- (c) A newly released song should go straight into personalized playlists, not just the "New Releases" list.

<details>
<summary>Show solution</summary>

**Approach:** Ask whether what's missing is item history or user history.

- (a) **Content cold start**: the item has no interactions; collaborative filtering fails.
- (b) **User cold start**. There are already three clicks. If even one of those videos has reliable neighbors, ItemCF can use it as a seed. A quick exit and a completed view give different evidence of interest.
- (c) **Content cold start**: the new song (item) lacks behavior and wants to enter personalization by borrowing content.

**Key points:**
- The "subject" of content cold start is a new item; of user cold start, a new user.
- Their solutions differ: items borrow content mappings; users borrow meta-learning/segmentation.

</details>

---

**Problem 5.2.2 — Filling In the CB2CF Mapping** 🟢 Easy

CB2CF learns a mapping function $f$ that maps a new item's content features $c_i$ into the collaborative-filtering space. Complete the output expression and explain the role of the constraint optimization module.

<details>
<summary>Show solution</summary>

**Approach:** Recall CB2CF's three modules and the mapping definition.

The mapping output is:

$$\hat{v}_i = f(c_i)$$

where $f: \mathcal{C} \rightarrow \mathcal{V}$ is realized by the mapping network (stacked fully-connected layers). The **constraint optimization module** applies a cosine-similarity constraint to keep $\hat{v}_i$ semantically consistent with the true CF embedding $v_i$ — otherwise the mapping might "appear to converge" while drifting away from the collaborative space, causing new items to be wrongly recommended.

**Key points:**
- A new item has no interactions, yet its content $c_i$ through $f$ yields a CF representation.
- Constraint optimization is what guarantees the mapping works; do not skip it.

</details>

---

**Problem 5.2.3 — Interpreting the MetaEmbedding Meta-Loss** 🟡 Medium

MetaEmbedding's meta-loss is $l_{\text{meta},i} = \alpha l_a(\phi_{[i]}^{\text{init}}) + (1-\alpha) l_b(\phi_{[i]}')$. Explain: (1) what do the two terms each measure? (2) What happens if $\alpha=1$? (3) Why is it said to optimize "learnability" rather than the embedding itself?

<details>
<summary>Show solution</summary>

**Approach:** Decompose the meta-loss against the two-stage process.

(1) **$l_a(\phi_{[i]}^{\text{init}})$** measures the initial embedding's direct quality on the first batch (cold-start opening performance); **$l_b(\phi_{[i]}')$** measures quality after one gradient-adaptation step (adaptation performance after a few interactions).

(2) If $\alpha=1$, only $l_a$ remains; the generator **optimizes initial quality only** and no longer cares about "can it adapt quickly" — new items get a good starting point but are hard to fine-tune, defeating the purpose of fast cold-start convergence.

(3) It does not fix a dead vector for a specific item; instead it repeatedly rehearses "initialize → adapt → evaluate" on many established items, learning to **generate starting points with good initial performance and strong adaptation potential**. Faced with a real new item, that starting point converges quickly with a little real data — what's optimized is "how learnable it is".

**Key points:**
- $\alpha$ balances "opening" against "adaptation".
- Meta-learning = learning how to learn, not learning a fixed answer.

</details>

---

**Problem 5.2.4 — Designing a POSO Retrofit** 🔴 Hard

You have a weight-shared MLP ranking model. Online, recommendations for new users perform far worse than for old users, even though an `is_new_user` feature has been added. Propose a retrofit following the POSO-MLP approach: write out the mathematical form of the submodules and the gate, and explain why this solves "feature submergence".

<details>
<summary>Show solution</summary>

**Approach:** Follow POSO-MLP's three-part retrofit.

**Submodules:** introduce $K$ parallel MLP submodules, each with independent weights:

$$f_i(x) = \sigma(W_i x + b_i), \quad i=1,\ldots,K$$

**Gate:** the personalized gate takes $x^{pc}$ (including `is_new_user`, activity level, etc.) and outputs per-submodule weights:

$$g_i(x^{pc}) = \text{softmax}(\text{MLP}_{gate}(x^{pc}))_i$$

**Final output:** the weighted combination of all submodules:

$$\hat{y} = \sum_{i=1}^K g_i(x^{pc}) \cdot f_i(x)$$

**How would you test the gate?** Record the weight distributions for new and returning users. Compare the flag-only baseline and the gated model on the same candidates and held-out users. If results fail to improve for new users, check the features, sample size and training objective.

**Key points:**
- A soft gate lets several modules contribute, and the weights can change with user state.
- The gate dynamically allocates submodule weights by user features, smoothly transitioning between new and old users.

</details>

---

**🏆 Challenge: A Cold-Start Combo**

A short-video app faces both at once: new creators' content (content cold start) and newly registered users (user cold start). Write a plan of at most 200 words explaining how you would **combine** CB2CF / MetaEmbedding / POSO to address each, and identify which step depends most on "the quality of existing items' CF vectors".

<details>
<summary>Hint</summary>

- For an unseen film, use CB2CF to estimate its position in the retrieval index. Separately, use MetaEmbedding to initialize its ranking vector and measure the error after the first few observations.
- On a first visit, start with explicit choices and the current page. Use a POSO-style gate to combine scores. Add ItemCF candidates after a useful interaction, and measure results for new and returning users separately.
- The step most dependent on "existing items' CF vector quality" is **CB2CF** — its constraint optimization needs trustworthy true CF embeddings as alignment targets; if the underlying CF model is poor, the mapping distorts too.

</details>

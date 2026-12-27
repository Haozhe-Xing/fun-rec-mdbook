<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~20 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Book Overview and Technology Map

Use the shelf from [Section 1.1](./recommender-system-basics.md) to diagnose a missing recommendation. A reader wants the graph search guide C, but both slots show articles about trees. Trace C through the logs to find the right place to start.

| What the logs show | Where to look next |
| --- | --- |
| C never entered the shortlist. | [Part 2](../part2-retrieval/README.md) covers candidate sources and index updates. |
| C entered the shortlist but scored poorly. | [Part 3](../part3-ranking/README.md) explains which features a ranker uses. |
| C ranked second but disappeared before display. | [Part 4](../part4-rerank/README.md) covers list composition and display rules. |
| C has no clicks because it was never displayed. | [Part 5](../part5-trends/README.md) distinguishes missing exposure from an ignored impression. |

---

## 1.2.0 One Map, Two Storylines

As you follow the two paths, track each model’s output. It might assign C a score or predict the tokens that identify C.

![Capability evolution of recommendation algorithms and the book's chapter map](../images/part1-ability-map.svg)

- **Parts 1–5** follow candidates through representation, retrieval, ranking and re-ranking.
- **Parts 6–10** start with item IDs and sequence models and explore how to generate candidates or an entire list.

[Part 11](../part11-project/README.md) connects offline training to serving in a movie recommendation project. [Part 12](../part12-computational-advertising/README.md) adds advertising bids and budgets.

---

## 1.2.1 Foundations of discriminative recommendation

Parts 1–5 follow a request through the pipeline and examine its limitations.

| Part | Theme | Position in the Pipeline | Core Content |
|------|------|----------------|----------|
| **Part 1** | Introduction and Overview | — | Two paradigms, three-stage funnel, ecosystem triangle, feature and Embedding basics |
| **Part 2** | Fast Candidate Retrieval | ① Retrieval | Collaborative filtering / vector retrieval / two-tower / sequence retrieval / streaming index |
| **Part 3** | Accurate Preference Prediction | ② Ranking | Wide&Deep / feature crossing / sequence modeling / multi-objective / multi-scenario |
| **Part 4** | Re-ranking and Diversity Modeling | ③ Re-ranking | Greedy re-ranking (MMR/DPP) / personalized re-ranking (PRM) |
| **Part 5** | Frontier Trends | Cross-stage | Model debiasing / cold start / evolution of the generative paradigm |

### Retrieval: From 100 Million to Thousands (Part 2)

Reducing 100 million articles to 1,000 illustrates the scale. The actual shortlist depends on downstream capacity and the cost of missing relevant articles. Five sections cover where candidates come from and how to find them quickly.

- **Collaborative filtering** — the classic starting point: from ItemCF's item similarity, through Swing's industrial optimization and UserCF's user perspective, to matrix factorization mapping users/items into latent vectors, pioneering vectorization.
- **I2I vector retrieval** — transplanting Word2Vec's sequence-modeling ideas into recommendation: from Item2Vec's direct transfer, to EGES fusing side attributes, to Airbnb embedding business objectives into sequence construction.
- **Two-tower models (U2I)** — encoding users and items separately as vectors, represented by FM, DSSM, and YoutubeDNN, enabling efficient vector retrieval.
- **Sequential retrieval.** MIND uses several vectors for different interests. SDM separates the recent session from longer-term preferences.
- **Streaming indexes.** Trinity counts historical activity by cluster. Streaming VQ updates item assignments as new data arrives.

### Ranking: From Thousands to Hundreds (Part 3)

A ranker estimates the reader’s response to each candidate. Before comparing models, check whether they predict clicks, reading time or both.

- **Wide & Deep** — jointly training a linear model and a deep network, establishing the foundational "memorization + generalization" framework.
- **Feature crossing** — from FM's second-order crossing, through DeepFM and xDeepFM, toward automatic high-order crossing.
- **Sequence modeling** — DIN uses attention to dynamically activate history based on the candidate; DIEN explicitly models the temporal evolution of interests.
- **Multi-objective / multi-scenario** — MMoE and ESMM balance multiple objectives; multi-tower and dynamic weights adapt to cross-scenario differences.

### Re-ranking: From Hundreds to One Screen (Part 4)

Ranking output is often highly homogeneous; re-ranking optimizes the whole-list experience while preserving relevance:

- **Greedy re-ranking.** MMR trades off relevance against similarity to selected articles. A DPP uses a determinant to capture quality and diversity in a set. Greedy selection can approximate the best set.
- **Personalized re-ranking.** PRM encodes the initial list with a Transformer and reorders its candidates using the reader’s preferences.

---

## 1.2.2 Generative recommendation, the project and advertising

Parts 6–10 explore how to generate recommendations. Part 11 builds a discriminative movie recommender for comparison. Part 12 adds advertiser bids and budget constraints.

| Chapter | Theme | In One Sentence |
|----|------|--------|
| **Part 6** | Generative foundations | Transformer / diffusion models / LLM workflows / item tokenization (semantic IDs) |
| **Part 7** | Scaling Law architectures | HSTU turns per-candidate scoring into user-level sequence modeling; RankMixer builds a hardware-aware unified architecture |
| **Part 8** | End-to-end generation | Compare what OneRec, OneSug and OneSearch take in and how their outputs map to items or search terms. |
| **Part 9** | Recommenders that think | Semantic alignment (LC-Rec) → reasoning activation (OneRec-Think) → autonomous reasoning (RecZero) |
| **Part 10** | Diffusion-model recommendation | DiffuASR data augmentation / AsymDiffRec·DMSG feature and diversity optimization |
| **Part 11** | Movie recommendation project | Trace one request across offline training, serving and the user interface. |
| **Part 12** | Computational advertising | Pricing, auctions, attribution, experiments and contract allocation |

---

## Common mistakes in 1.2

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Ignoring inputs | Raise C’s score before it enters retrieval | The ranker never sees C | Check the shortlist first |
| 2 | Memorizing model names without motivations | Reciting FM/DeepFM but unable to explain why high-order crossing is needed | Models exist to solve specific limitations; learning without motivation doesn't stick | For every model, first ask "what shortcoming of the previous method does it solve" |
| 3 | Mistakenly believing generative replaces discriminative | "Now that I've studied generative, I can skip the first half" | The two develop in parallel; generative approaches often build on discriminative representations | Treat the two storylines as complementary, not substitutes |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Two storylines | Discriminative (first half) / generative (second half) | The book's organizational skeleton — it determines how you categorize every model |
| Three-stage thread | Retrieval→ranking→re-ranking runs through the first half | Understand each chapter's position in the pipeline |
| Capability evolution | Memorization→generalization→understanding→reasoning | Explains why the technology keeps iterating rather than simply being replaced |
| Reading order | Foundations, generative methods and project, advertising | Study ranking before serving and business constraints |

### Common questions

**Q1. Why study Parts 1–5 before Part 6?**
> Once you know retrieval and ranking, you can compare scoring individual candidates with generating a semantic ID step by step.

**Q2: Must retrieval, ranking, and re-ranking all use deep learning?**
> A co-occurrence table can retrieve candidates, logistic regression can estimate click probability, and a topic rule can remove duplicates. Record results and latency as a baseline for future models.

**Q3: What order should I read in?**
> On a first pass, follow the shelf through Parts 1–4. If you are debugging a live system, use the log table above and go straight to the relevant section.

### Connections to Later Chapters

- **Part 2 Retrieval (Ch2.1–2.5)** expands this chapter's "Retrieval: from 100 million to thousands" into five algorithm families.
- **Part 3 Ranking (Ch3.1–3.5)** dives into the industrial implementation of the discriminative scoring function $f$.
- **Part 4 Re-ranking (Ch4.1–4.2)** wraps up the three-stage pipeline and connects to the trends chapter.
- **Part 5** moves from debiasing and cold start to generative recommendation.

---

## Practice Problems

---

**Problem 1.2.1 — Locating Chapters** 🟢 Easy

For each method, name the part, section and pipeline stage that cover it.
(a) DPP re-ranking　(b) YoutubeDNN two-tower　(c) DeepFM feature crossing　(d) Swing collaborative filtering

<details>
<summary>Show solution</summary>

**Approach:** Recall the three stages and the representative models of each.

| Algorithm | Position |
|------|------|
| (a) DPP re-ranking | Part 4 Re-ranking (Ch4.1 greedy re-ranking) |
| (b) YoutubeDNN two-tower | Part 2 Retrieval (Ch2.3 two-tower U2I) |
| (c) DeepFM feature crossing | Part 3 Ranking (Ch3.2 feature crossing) |
| (d) Swing collaborative filtering | Part 2 Retrieval (Ch2.1 collaborative filtering) |

**Key points:**
- Retrieval-side methods are lightweight and coverage-oriented; ranking-side methods deploy complex deep models.
- Re-ranking happens after ranking and optimizes list-level experience.

</details>

---

**Problem 1.2.2 — Classifying Capability Stages** 🟢 Easy

Classify the following techniques into one of the four capability stages — "memorization / generalization / understanding / reasoning":
(a) Collaborative-filtering co-occurrence　(b) Deep feature crossing　(c) Semantic IDs (RQ-VAE)　(d) OneRec-Think explicit reasoning

<details>
<summary>Show solution</summary>

**Approach:** Check against the capability-evolution curve.

- (a) Memorization (pure-ID co-occurrence)
- (b) Generalization (deep networks extrapolating to unseen combinations)
- (c) Understanding (items encoded as semantics-carrying tokens)
- (d) Reasoning (the model explicitly analyzes intent and gives reasons)

**Key points:**
- The four stages stack rather than replace; the same evolution curve threads the whole book.

</details>

---

**Problem 1.2.3 — Probing Motivations** 🟡 Medium

Why did "feature crossing" evolve from FM's second order to xDeepFM's automatic high order? Use a concrete example to illustrate: what kind of pattern would second-order crossing alone miss?

<details>
<summary>Show solution</summary>

**Approach:** Start from "what limitation is the model trying to solve." FM's second-order crossing only models **pairwise feature** combinations (e.g., gender×category). But in real businesses, value often comes from **higher-order interactions** — for example, the three-way combination "tier-1 city × young female × beauty category" is what triggers strong interest.

Linear and pairwise terms in three original features cannot directly represent their three-way product. You can build that feature by hand or use the compressed interaction network in xDeepFM to construct higher-order terms layer by layer. Network depth limits the explicit interaction order.

**Key points:**
- Second-order crossing = pairwise combinations; high-order crossing = multi-feature joint patterns.
- Evolution motive: insufficient expressiveness → automated high-order interaction.

</details>

---

**🏆 Challenge: Designing Your Reading Route**

Suppose a colleague "only knows SQL and basic logistic regression, has never touched deep learning," but urgently needs to get up to speed on your company's recommendation ranking module within two weeks. Based on this chapter's technology map, design a **two-week learning route** for them (listing which chapters to read per day/phase, what to skip, and why), and explain your reasoning (within 150 words).

<details>
<summary>Hint</summary>

Days 1–2, read 1.1 and 1.3 and list the fields in a ranking request. Days 3–4, use 2.1 and 2.3 to identify candidate sources. Days 5–9, read 3.1–3.3 and trace features and scores for one click. On day 10, inspect the project’s ranking interface. Save re-ranking and generation for later so the first two weeks focus on explaining live scores.

</details>

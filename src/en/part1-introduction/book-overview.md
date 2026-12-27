<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~20 min read</span>
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Intermediate</span>
</div>

# Book Overview and Technology Map

> Please read the three perspectives in [1.1](./recommender-system-basics.md) first. This chapter unfolds that "three-dimensional understanding" into a navigable **technology map**, helping you locate every chapter that follows.

Once you understand the core logic of recommender systems, the real challenge is turning that understanding into actionable technical solutions. Researchers and engineers have proposed hundreds of algorithms, and beginners often feel lost: how do these models relate to each other? Which one for which scenario? How do you assemble a complete system?

This chapter gives you a map. The book is organized along two main storylines — **discriminative** and **generative** — while also threading together the capability evolution from "memorization and generalization" to "understanding and reasoning."

After reading this chapter, you will be able to:

- State the logic behind the book's **two halves** and where each lands
- Relate Parts 1–5 to the recommendation pipeline and its limitations
- Explain why "retrieval → ranking → re-ranking" is the organizing thread of the discriminative storyline
- Connect generative methods in Parts 6–10 to the project in Part 11 and advertising in Part 12
- Complete 4 leveled practice problems to verify your grasp of the technology map

---

## 1.2.0 One Map, Two Storylines

The book's organization can be summarized in one diagram: the horizontal axis is **time/capability evolution** (from pure-ID memorization to LLM reasoning), and the vertical axis is **the two paradigm storylines** (discriminative vs generative).

![Capability evolution of recommendation algorithms and the book's chapter map](../images/part1-ability-map.svg)

- **First half: industrial practice of discriminative recommendation** — progressively deepening along the "retrieval → ranking → re-ranking" pipeline; the main battlefield of memorization and generalization capabilities.
- **Second half: the technology landscape of generative recommendation** — starting from the foundational paradigm, through Scaling Laws, end-to-end modeling, and reasoning capability to diffusion models; the exploration ground of understanding and reasoning capabilities.

> The two storylines **are not isolated**. Generative architectures often "end-to-end-ify" mature discriminative modules; meanwhile, discriminative techniques such as semantic IDs and feature crossing provide the representational foundation for generative approaches.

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

Retrieval is the pipeline's starting point: it must filter from hundreds of millions of items down to thousands of candidates within milliseconds. Its technical evolution unfolds across five sections:

- **Collaborative filtering** — the classic starting point: from ItemCF's item similarity, through Swing's industrial optimization and UserCF's user perspective, to matrix factorization mapping users/items into latent vectors, pioneering vectorization.
- **I2I vector retrieval** — transplanting Word2Vec's sequence-modeling ideas into recommendation: from Item2Vec's direct transfer, to EGES fusing side attributes, to Airbnb embedding business objectives into sequence construction.
- **Two-tower models (U2I)** — encoding users and items separately as vectors, represented by FM, DSSM, and YoutubeDNN, enabling efficient vector retrieval.
- **Sequence retrieval** — attending to the temporal information earlier methods ignored: MIND uses multiple vectors to represent diverse interests; SDM separates long- and short-term preferences and fuses them dynamically with gating.
- **Streaming index retrieval** — stepping outside model-internal compression: Trinity uses clustering statistics to preserve full historical interests; Streaming VQ lets the index structure adapt to data distribution in real time.

### Ranking: From Thousands to Hundreds (Part 3)

Ranking scores thousands of candidates precisely — the main battlefield of deep generalization:

- **Wide & Deep** — jointly training a linear model and a deep network, establishing the foundational "memorization + generalization" framework.
- **Feature crossing** — from FM's second-order crossing, through DeepFM and xDeepFM, toward automatic high-order crossing.
- **Sequence modeling** — DIN uses attention to dynamically activate history based on the candidate; DIEN explicitly models the temporal evolution of interests.
- **Multi-objective / multi-scenario** — MMoE and ESMM balance multiple objectives; multi-tower and dynamic weights adapt to cross-scenario differences.

### Re-ranking: From Hundreds to One Screen (Part 4)

Ranking output is often highly homogeneous; re-ranking optimizes the whole-list experience while preserving relevance:

- **Greedy re-ranking** — MMR linearly combines relevance and diversity; DPP uses a determinant framework to control diversity more precisely.
- **Personalized re-ranking** — PRM uses a Transformer to model mutual influence among items, achieving end-to-end personalized list generation.

---

## 1.2.2 Generative recommendation, the project and advertising

Parts 6–10 explore how to generate recommendations. Part 11 builds a discriminative movie recommender for comparison. Part 12 adds advertiser bids and budget constraints.

| Chapter | Theme | In One Sentence |
|----|------|--------|
| **Part 6** | Generative foundations | Transformer / diffusion models / LLM workflows / item tokenization (semantic IDs) |
| **Part 7** | Scaling Law architectures | HSTU turns per-candidate scoring into user-level sequence modeling; RankMixer builds a hardware-aware unified architecture |
| **Part 8** | End-to-end generation | OneRec (recommendation) / OneSug·OneSearch (search) / EGA (ads) replace the pipeline with a single model |
| **Part 9** | Recommenders that think | Semantic alignment (LC-Rec) → reasoning activation (OneRec-Think) → autonomous reasoning (RecZero) |
| **Part 10** | Diffusion-model recommendation | DiffuASR data augmentation / AsymDiffRec·DMSG feature and diversity optimization |
| **Part 11** | Production-grade project | Full-stack movie recommendation: offline training + online serving + frontend + Docker deployment |
| **Part 12** | Computational advertising | Pricing, auctions, attribution, experiments and contract allocation |

---

## Common mistakes in 1.2

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Treating chapters as isolated algorithms | "This chapter covers DIN, the next covers DIEN — they're unrelated" | Chapters are consecutive stages on one pipeline; each chapter's output feeds the next | Always understand each chapter through its "pipeline position" |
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
> A: No. Retrieval often uses lightweight methods (collaborative filtering, two-tower); only ranking deploys the most complex deep models; re-ranking can use rules or lightweight models. Complexity increases as candidates shrink.

**Q3: What order should I read in?**
> A: Strictly in Part 1→5 order. Later chapters often presuppose earlier ones (e.g., sequence modeling builds on feature crossing).

### Connections to Later Chapters

- **Part 2 Retrieval (Ch2.1–2.5)** expands this chapter's "Retrieval: from 100 million to thousands" into five algorithm families.
- **Part 3 Ranking (Ch3.1–3.5)** dives into the industrial implementation of the discriminative scoring function $f$.
- **Part 4 Re-ranking (Ch4.1–4.2)** wraps up the three-stage pipeline and connects to the trends chapter.
- **Part 5** moves from debiasing and cold start to generative recommendation.

---

## Practice Problems

---

**Problem 1.2.1 — Locating Chapters** 🟢 Easy

Place each of the following algorithms into its correct position in the pipeline (write the corresponding Part/chapter):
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

With only second-order crossing, the model cannot explicitly capture such third-order (and higher) synergy signals; it can only approximate them implicitly, limiting expressiveness. xDeepFM and its kin use vectors/neural networks to learn arbitrary-order crossings **automatically**, escaping manual feature engineering and covering high-order patterns.

**Key points:**
- Second-order crossing = pairwise combinations; high-order crossing = multi-feature joint patterns.
- Evolution motive: insufficient expressiveness → automated high-order interaction.

</details>

---

**🏆 Challenge: Designing Your Reading Route**

Suppose a colleague "only knows SQL and basic logistic regression, has never touched deep learning," but urgently needs to get up to speed on your company's recommendation ranking module within two weeks. Based on this chapter's technology map, design a **two-week learning route** for them (listing which chapters to read per day/phase, what to skip, and why), and explain your reasoning (within 150 words).

<details>
<summary>Hint</summary>

Prioritize the "pipeline mainline": Part1 → Part2 retrieval → Part3 ranking (Wide&Deep, feature crossing, sequence modeling); re-ranking and trends can be deferred; generative (Parts 6–10) can be skipped for now. The reasoning: the ranking module depends most on Part3, and the deep-learning foundation can be approached smoothly through Wide&Deep.

</details>

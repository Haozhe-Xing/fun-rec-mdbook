<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~25 min read</span>
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Beginner</span>
</div>

# What Is a Recommender System

You have just read an introduction to binary trees. Four articles are in the running for two spaces on your shelf. A and B both cover tree traversal, C covers graph search and D covers stacks. Which two will you see?

![Retrieval finds C, A, D and B. Ranking gives A 92, B 90, C 84 and D 73. Reranking leaves A and C.](../images/book-shelf-selection.svg)

1. **Retrieval** decides which articles get a chance. Start with what other readers of this tutorial read next. The scoring model will never see anything outside the shortlist.
2. **Ranking** scores each article. By the numbers alone, A and B would fill both slots.
3. **Reranking** looks at the pair. Suppose an editor asks for two different topics. Once A covers trees, C is the highest-scoring article on a different topic.

What if you have a test on tree traversal tomorrow? Would you still insist on a different topic? These scores are illustrative. The rule depends on what the reader needs.

## 1.1.0 Three Perspectives: From Micro to Macro

The same shelf lets us examine a recommendation at three levels.

| Perspective | Object of Observation | Core Question |
|------|----------|----------|
| One article | How well it matches a reader | Why did A score 92? |
| One request | From the catalog to two slots | At which step did C make the cut? |
| Long-term effects | Readers, authors and the platform | Did people read more? Did new authors reach readers? |

---

## 1.1.1 The Micro Perspective: Two Fundamental Paradigms of the Recommendation Problem

One approach starts with articles A, B, C and D and estimates the reader’s interest in each. Another takes the reading history and predicts article IDs in sequence.

Three kinds of information help explain both approaches.

- **User.** The reader saved a binary tree tutorial and marked some earlier suggestions as uninteresting.
- **Item.** Article A covers tree traversal and takes about eight minutes to read.
- **Context.** The reader just searched for “exam revision” before opening the shelf.

The recent search can help the model score article A or predict the next article ID.

### The First Approach: Discriminative Recommendation

Given a reader, a candidate article and the current context, the model computes a score. It might estimate click probability or reading time, or simply give us an ordering.

$$Score = f(User, Item, Context)$$

For click prediction, we train on past impressions and clicks. For reading time, we also need to know how long the reader stayed after each click.

![The core of discriminative recommendation: a scoring function](../images/part1-score-function.svg)

In the diagram, $U$, $I$ and $C$ denote the user, item and context. To score B, keep the reader and context fixed and substitute B’s article features.

### The Talent-Show Judge

> Imagine a judge who awards A, B, C and D scores of 92, 90, 84 and 73. We know A ranks first. A score of 92 alone gives us no basis for predicting a 92% chance of a click.

### The Second Approach: Generative Recommendation

In generative retrieval, a model uses reading history and context to predict item identifiers. Here $I_1$ through $I_k$ denote the $k$ returned IDs.

$$[I_1, I_2, \ldots, I_k] = g(User, Context)$$

One implementation gives each article an identifier made of several tokens. The model predicts the first token, uses it to predict the next and continues until the ID is complete. [TIGER](https://arxiv.org/abs/2305.05065) uses semantic IDs of this kind.

![The core of generative recommendation: sequence generation](../images/part1-e2e-generative.svg)

After decoding, look up the IDs in the catalog. An unknown ID, a withdrawn article or an access restriction can leave a slot to fill.

> A system can generate article IDs and then use a scoring model to compare the articles. The final two articles on the screen tell us little about which models ran behind the scenes.

### Four Stages of Capability Evolution

Consider a newly published guide to graph search. Each approach has different information to work with.

1. **Co-occurrence.** “Readers of A also read C” is useful once people have read C. A new article offers little such evidence.
2. **Feature combinations.** A model can combine “reader saved a tree traversal guide” with “article covers graph traversal” even for a pair it has never seen.
3. **Semantic IDs.** Identifiers built from content vectors can share tokens across similar articles. A new article still needs an ID and a way to enter retrieval.
4. **Generated explanations.** A model might write, “You studied tree traversal. This guide applies the same idea to graphs.” Check both the reading history and the guide itself.

A single shelf can use all four techniques. Even a factually accurate explanation may tell us little about why a particular model assigned 84 points.

---

## 1.1.2 The Industrial Perspective: Two Technology Routes at Scale

At one microsecond per article, scoring 100 million articles in sequence would take 100 seconds. Scoring 1,000 would take one millisecond. This estimate covers serial scoring alone. Parallelism, retrieval and data transfer all affect actual latency.

### The Discriminative Answer: A Multi-Stage Pipeline

We can spend a little computation selecting candidates, then compare the shortlist more carefully. The diagram splits the work into three steps. [YouTube’s recommendation paper](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) describes two main stages, candidate generation and ranking.

![The three-stage pipeline architecture of an industrial recommender system](../images/part1-recommendation-pipeline.svg)

- **Retrieval.** Within the time and candidate limits, try to miss as few relevant articles as possible. Combine articles on the same topic with articles often read together.
- **Ranking.** Score each candidate. A and B come out on top, followed by C.
- **Re-ranking.** Consider articles together. If the shelf requires distinct topics, keep A and give the second slot to C.

If C never entered the shortlist, inspect retrieval. If C scored highly but disappeared, inspect list rules. Keep the candidates and scores from each step so you can tell the difference.

### The Generative Answer: End-to-End Generation

Another option is to train a model to predict the entire list for a request. When generating the second item it can condition on the first, so it can learn which items work together.

Reuse the shelf example to evaluate it. After A, does the model pick C from a different topic? What fills the gap if an article has been withdrawn? Compare the fraction of valid IDs, topic coverage and time to generate the full list with the staged approach.

The demo expands the catalog to 100 million items and keeps ten for display.

If retrieval keeps only A, B and D, can ranking pick C? C must first reenter the candidate pool.

<iframe title="Trace candidates through retrieval, ranking and re-ranking" src="../viz/part1-pipeline.html?embed&vizId=part1-pipeline" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

At each step, note how many candidates remain. How many later scoring operations does the first large reduction save?

---

## 1.1.3 The Macro Perspective: Building a Win-Win Ecosystem

Suppose 100 readers see the new shelf and eight finish a recommended article. That gives an observed completion rate of 8%. Some might have found the same article through search or bookmarks anyway.

To estimate the added reading, randomly assign readers to the new or old shelf. Count people who finish a target article through any route during the same period. If eight of 100 finish in the new group and seven of 100 in the old group, the observed difference is **one percentage point**. A difference of one reader in samples this small leaves considerable uncertainty.

![The triangular relationships in the recommender-system ecosystem](../images/part1-ecosystem.svg)

- **Readers and authors.** Track completions and how often readers discover a new author.
- **Content.** Measure the fraction of the catalog shown in a week. Repeating the same article can raise impressions while leaving the number of distinct articles unchanged.
- **Platform.** Track repeat recommendations and next-week return visits alongside clicks to spot possible longer-term costs.

---

## Common mistakes in 1.1

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Checking ranking alone | Tune C’s score repeatedly | C never entered the shortlist | Inspect retrieval logs |
| 2 | Confusing IDs with content | Assume the model wrote an article | It generated an ID | Look up that ID |
| 3 | Confusing rate and lift | Credit the shelf for all 8% | The old shelf had readers too | Compare randomized groups |
| 4 | Measuring clicks alone | Show the same article repeatedly | Click totals hide repetition | Measure repeats and catalog coverage |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Discriminative recommendation | $Score=f(U,I,C)$ | Compare candidate scores |
| Generative recommendation | $[I_1,\ldots,I_k]=g(U,C)$ | Predict article IDs |
| Three-stage pipeline | Retrieve, rank and re-rank | Find where an article dropped out |
| End-to-end generation | Learn list selection jointly | Condition on previous choices |
| Ecosystem | People, content and platform | Check completions, coverage and return visits |

### Common questions

**Q1: Which is better, discriminative or generative?**
> When candidates and a scoring target are available, start with a ranker. For predicting a sequence of IDs, try a generative model. Compare both on the same catalog, time budget and evaluation target.

**Q2: Why not just show users the entire item pool and let them pick?**
> The shelf has two slots. Readers can still browse the full catalog. The shelf chooses two articles worth seeing first.

**Q3: Why can the retrieval stage use "simple models"?**
> A small cost per item adds up over the whole catalog. Use an inexpensive first pass, then check how many relevant articles it missed.

### Connections to Later Chapters

- **1.2** (book overview) maps this section's three perspectives onto the book's technology map, locating each chapter on the capability-evolution curve.
- **2.1–2.5** (retrieval) expands the concrete algorithm families of "retrieval" within the three stages.
- **3.1–3.5** (ranking) dives into the engineering implementation of the discriminative scoring function $f$.
- **5.3** (evolution of the generative paradigm) echoes this section, systematically tracing the leap from discriminative to generative.

---

## Practice Problems

**Problem 1.1.1 — Distinguishing Paradigms** 🟢 Easy

Given the following two system descriptions, determine whether each is closer to the **discriminative** or **generative** paradigm, and explain why.

- (a) The system computes a "probability the user clicks" for each candidate ad, ranks by probability, and shows the top 5.
- (b) A system reads the last 20 plays and decodes the next three video IDs in sequence.

<details>
<summary>Show solution</summary>

**Approach:** Grasp the difference in the "questions asked" by the two paradigms — is it per-candidate scoring, or directly producing a sequence?

- **(a) Discriminative:** computing a click probability separately for each candidate ad and then ranking is exactly the "score one by one, select the best" of $Score=f(U,I,C)$.
- **(b) Generative.** The model decodes IDs from the history, corresponding to $[I_1,I_2,I_3]=g(U,C)$.

**Key points:**
- System (a) predicts a click probability for each ad. System (b) predicts the next ID.
- Both can return a list of IDs. Inspect the model’s prediction target.

</details>

---

**Problem 1.1.2 — Completing the Pipeline** 🟢 Easy

A recommender system faces 100 million items and finally shows 10. Fill in the correct stage names in the brackets so it matches the industrial funnel:

`Full item pool (100M) → [ ① ] → Candidates (~2000) → [ ② ] → Candidates (~200) → [ ③ ] → Final list (10 items)`

<details>
<summary>Show solution</summary>

**Approach:** Recall the "progression of responsibilities" in the three-stage funnel.

```
Full item pool (100M) → [ Retrieval ] → Candidates (~2000)
                      → [ Ranking ] → Candidates (~200)
                      → [ Re-ranking ] → Final list (10 items)
```

**Key points:**
- **Retrieval** keeps relevant candidates, **ranking** compares their scores and **re-ranking** considers the combination on screen.
- The scale shrinks level by level: 100M → thousands → hundreds → ten.

</details>

---

**Problem 1.1.3 — Analyzing the Accuracy Trap** 🟡 Medium

A news app finds that immediately recommending another "World Cup final" story to a user who just finished reading one achieves a 95% click-through rate. The product manager concludes the recommendation is "highly precise." Point out what's wrong with this conclusion, and propose a more reasonable evaluation perspective.

How would you interpret a CTR of 60% or 95% in a randomized control group?

<details>
<summary>Show solution</summary>

**Approach:** Use the "accuracy trap" framework to examine the mismatch between metrics and value.

**Answer** The 95% figure describes clicks on the stories shown. In a comparable randomized experiment, a 60% control CTR gives an observed lift of 35 percentage points. A 95% control CTR gives zero observed lift. Check uncertainty using sample sizes and track how repetition affects long-term engagement.

More reasonable evaluation perspectives:
1. **Incremental value:** does the recommendation lead the user to discover content they "would not have sought out on their own" (diversity, exploration)?
2. **Ecosystem health:** is the system sinking into an "ever-narrowing" filter bubble that damages long-term retention?
3. **Multi-objective balance:** beyond CTR, does the system also weigh long-term metrics like watch time, shares, and follows?

**Key points:**
- High technical metrics do not equal high user value.
- Evaluation should look beyond single-point accuracy to the long term and the ecosystem.

</details>

---

**🏆 Challenge: Making the Design Trade-off**

Suppose you need to build a recommender system from scratch for a new app with 10 million daily active users. Write an argument of no more than 150 words explaining: given sparse early-stage data and limited compute, why should you **prioritize the discriminative three-stage pipeline** over an end-to-end generative architecture? Also indicate which kinds of scenarios could pilot generative approaches once the business matures.

<details>
<summary>Hint</summary>

Compare the two architectures across "data requirements, compute cost, interpretability, and iteration controllability"; in the mature stage, start generative pilots in components such as **candidate generation/retrieval** or **re-ranking diversity**.

</details>

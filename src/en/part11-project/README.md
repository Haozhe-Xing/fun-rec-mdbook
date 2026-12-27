<div class="part-banner">
<h2 style="color: white; margin: 0 0 8px 0;">Part 11 · Building a Movie Recommender</h2>
<p style="color: rgba(255,255,255,0.85); margin: 0;">You just rated a film. What can change on your next visit, and what has to wait for the next training run?</p>
<p style="color: rgba(255,255,255,0.7); font-size: 0.9em; margin: 8px 0 0 0;">6 lessons · Trace retrieval, ranking and deployment with a tiny dataset</p>
</div>

Film 20 has code 2 in the vocabulary. Export films `[10, 20]` in that order and their row indices are 0 and 1. Looking up row 2 would go out of bounds. In a larger matrix the same mistake could silently return another film. Start with two films, trace the lookup by hand, then check what happens when a service loads a new version.

---

## Chapters

| Chapter | Topic | The Big Idea |
|---------|-------|--------------|
| **11.1** | Project Introduction and Goals | Clarify the gap between offline evaluation and online deployment; settle the technology choices and the learning path |
| **11.2** | System Architecture Design | Decouple offline from online; the classic funnel of retrieval → ranking → re-ranking |
| **11.3** | Offline Pipeline | Feature engineering, YoutubeDNN/DeepFM training, embedding generation, feature ingestion, and model deployment |
| **11.4** | Online Pipeline | Cold start (UCB), multi-route retrieval (Snake Merge), DeepFM ranking, diversity re-ranking |
| **11.5** | Frontend and Interaction | Five Vue 3 pages, Pinia state, search debouncing, a rating-driven data feedback loop |
| **11.6** | Deployment and Operations | Orchestrate five services with one Docker Compose command; health checks and troubleshooting |

---

## What You Will Be Able to Do After This Part

- 🟢 **Describe** the responsibility boundary between the offline and online systems, and how the storage layer decouples them
- 🟢 **Explain** why the funnel architecture is necessary: light models filter candidates in retrieval, heavy models score precisely in ranking
- 🟡 **Implement** the training loop for YoutubeDNN retrieval and DeepFM ranking, and understand why item embeddings are precomputed
- 🟡 **Design** a cold-start strategy (UCB exploration + preferred genres + popular fallback) and multi-route retrieval fusion (Snake Merge)
- 🔴 **Deploy** a multi-container system with PostgreSQL/Redis/Elasticsearch/backend/frontend, and troubleshoot common problems
- 🟢 **Complete** the tiered practice problems in each section to consolidate the engineering essentials

---

## Key Concepts

| Concept | Section | Relevance |
|----------|---------|-----------|
| Offline vs. online | 11.2 | The fundamental boundary of recommender engineering; the quality-vs-latency trade-off |
| Funnel architecture (retrieval → ranking → re-ranking) | 11.2 | The backbone of industrial recommendation |
| Item embedding precomputation | 11.3 | The prerequisite for millisecond-level online vector search |
| Cold start / UCB | 11.4 | The exploration-exploitation balance for new users with no behavior |
| Multi-route retrieval + Snake Merge | 11.4 | Fusion compensates for the coverage gaps of any single strategy |
| Data feedback loop | 11.5 | Frontend behavior feedback drives feature updates and recommendation improvements |

---

## Where to start

- Review [1.1 What Is a Recommender System](../part1-introduction/recommender-system-basics.md), [2.3 Two towers](../part2-retrieval/two-tower.md) and [3.2 Feature crossing](../part3-ranking/feature-crossing.md). Separate candidate generation from scoring.
- [11.1 Project goals](./project-intro.md) and [11.2 System architecture](./project-architecture.md) introduce a discriminative baseline for comparison with the generative approaches in the previous chapters.
- **Try the lab first with Python 3.10+ and NumPy.** Put the `# lab` snippets from [11.3 Offline pipeline](./offline-pipeline.md) and [11.4 Online pipeline](./online-pipeline.md) into one file in reading order. Run it to see three lines of output. Remove the new matrix and predict which version the next request will use.
- [11.5 Frontend](./frontend.md) and [11.6 Deployment](./deployment.md) walk through a larger application. To run the full system, use the upstream `web_project/` in `datawhalechina/fun-rec` with its dependencies in a separate local environment. Check the paths and interfaces in your revision. The teaching excerpts omit some application code.

# Recommender systems

With thousands of films to choose from, which should appear first? You’ll build a **movie recommender** that uses ratings to give each viewer a personal watchlist. You can even set a rule that limits action films to two in a row.

Try it with articles. **Pick the pair with the highest total score.** Pick again, this time choosing two different topics.

- A and B both cover tree traversal. They score 92 and 90.
- C covers graph search and scores 84. D covers stacks and scores 73.

**[Check your two pairs in Section 1.1](part1-introduction/recommender-system-basics.md)**

![A and B score highest. When the two articles must cover different topics, C replaces B.](images/book-shelf-selection.svg)

A and B score 182 together. With the new rule, A and C win with 176. Why did B lose its spot even though its score stayed the same? If you noticed that A already covers tree traversal, you’ve explained the last step in the diagram, **reranking**.

## Content Map

Parts 1–4 follow a request as the system finds articles, scores them and arranges the shelf. To build a working service, try the movie recommender in Part 11.

| Part | Theme | What You Will Learn |
| --- | --- | --- |
| [Part 1](part1-introduction/README.md) | Recommender Systems at a Glance | The basic problems of recommendation, a technical map, and feature & embedding fundamentals |
| [Part 2](part2-retrieval/README.md) | Fast Candidate Retrieval | Collaborative filtering, vector retrieval, two-tower models, sequential retrieval, streaming indexes |
| [Part 3](part3-ranking/README.md) | Accurate Preference Prediction | Wide&Deep, feature crossing, sequence modeling, multi-task learning, multi-scenario modeling |
| [Part 4](part4-rerank/README.md) | Re-ranking for Diversity | MMR, DPP, personalized re-ranking, and list-level optimization |
| [Part 5](part5-trends/README.md) | Frontier Trends | Debiasing, cold start, and the evolution toward generative recommendation |
| [Part 6](part6-gr-basic/README.md) | Foundations of Generative Recommendation | The generative paradigm, LLM basics, codebooks, semantic IDs |
| [Part 7](part7-scaling/README.md) | Scaling Generative Ranking | HSTU, generative ranking, MTGR, RankMixer, OneTrans |
| [Part 8](part8-e2e/README.md) | End-to-End Generative Applications | End-to-end generative modeling in recommendation, search, and advertising |
| [Part 9](part9-thinking/README.md) | Thinking and Reasoning in Recommendation | Semantic alignment, reasoning frameworks, autonomous reasoning exploration |
| [Part 10](part10-diffusion/README.md) | Diffusion Models for Recommendation | Diffusion basics, data augmentation, recommendation applications |
| [Part 11](part11-project/README.md) | Building a Movie Recommender | System architecture, offline pipeline, online pipeline, frontend, and deployment |
| [Part 12](part12-computational-advertising/README.md) | Computational Advertising | Ad allocation, auctions, bidding, attribution, experiments and fraud detection |

Calculate a similarity score from [library records](part2-retrieval/collaborative-filtering.md). To see how one pick changes the scores of the remaining items, try [choosing three out of five](part4-rerank/greedy-rerank.md).

Two readers save the same articles in reverse order. Can a method that only counts shared saves tell them apart? Compare [how a model finds neighbours](part2-retrieval/vector-recall-i2i.md) with [how it uses reading order](part2-retrieval/sequence-recall.md).

The later chapters cover [how language models learn to recommend](part6-gr-basic/llm-foundation.md) and computational advertising. Look up unfamiliar terms in the [glossary](GLOSSARY.md).

This book builds on Datawhale’s open-source [fun-rec](https://github.com/datawhalechina/fun-rec).

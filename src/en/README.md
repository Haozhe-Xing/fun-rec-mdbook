# Recommender systems

You just saved a tutorial on binary trees. What should appear when you next open your reading list? There are two slots. Would you fill both with articles on trees or save one for graph search?

![Retrieval, ranking and reranking leave articles A and C on the shelf.](images/book-shelf-selection.svg)

- Follow [one request through three stages](part1-introduction/recommender-system-basics.md) to see how an article gets picked from thousands.
- Calculate a similarity score with [three books and eight readers](part2-retrieval/collaborative-filtering.md).
- See [why the runner-up can lose its place](part4-rerank/greedy-rerank.md) when the list is reranked.
- To learn from reading order, start with [what counts as a neighbour](part2-retrieval/vector-recall-i2i.md) and then see [how language models learn to recommend](part6-gr-basic/llm-foundation.md).

This book builds on Datawhale’s open-source [fun-rec](https://github.com/datawhalechina/fun-rec). The later sections also cover generative recommendation and computational advertising.

## Content Map

For a first pass, follow one request from retrieval to reranking in Parts 1–4. If you want to build the service, open Part 11 and trace a request back to the offline data.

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
| [Part 11](part11-project/README.md) | Building a Generative Recommender | System architecture, offline pipeline, online pipeline, frontend, and deployment |
| [Part 12](part12-computational-advertising/README.md) | Computational Advertising | Ad allocation, auctions, bidding, attribution, experiments and fraud detection |

**Try it.** Give two readers the same saved articles in reverse order. Would a method based on shared saves tell them apart? Compare your prediction with the [sequence model](part2-retrieval/sequence-recall.md).

Look up unfamiliar terms in the [glossary](GLOSSARY.md).

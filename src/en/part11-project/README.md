<div class="part-banner">
<h1>Part 11 · Building a movie recommender</h1>
</div>

Use a small catalogue to export item vectors, load an index, serve a request and return a watchlist. Trace which records can change as soon as a viewer rates a film and which results depend on the next training run.

## Chapters

| Section | What to try |
| --- | --- |
| [11.1 Project Introduction & Goals](./project-intro.md) | List the inputs and outputs for a first working service. |
| [11.2 System Architecture Design](./project-architecture.md) | Trace a request through the components and identify the data prepared offline. |
| [11.3 Offline Pipeline](./offline-pipeline.md) | Encode films and export a matrix together with its row mapping. |
| [11.4 Online Pipeline](./online-pipeline.md) | Merge candidates from several sources and handle new viewers and duplicate films. |
| [11.5 Frontend](./frontend.md) | Check which results appear when two search responses arrive out of order. |
| [11.6 Deployment](./deployment.md) | Check service health in dependency order and confirm that data versions agree. |

## What You Will Be Able to Do After This Part

Film 20 has vocabulary code 2. A two-row matrix is exported in film order `[10, 20]`. Which row should you read? What changes after an export in order `[20, 10]`?

<details>
<summary>Check your reasoning</summary>

With zero-based indexing, read row 1 first and row 0 after reordering. Code 2 is a vocabulary index. Using it directly would exceed the bounds of this matrix. With a larger matrix the same error could silently return the wrong film. Version the row map together with the matrix and check the lookup against the original film ID.

</details>

## Key Concepts

**Offline and online components** exchange model artefacts, features and indexes. In the project YouTubeDNN retrieves candidates and DeepFM ranks them. An immediately recorded rating and a periodically trained model can have different update times.

**Candidate merging** has to handle duplicates and short lists. Follow one film from the popularity list and one retrieved by vector similarity. Watch the order in Snake Merge and check how the final reranker changes the display.

## Where to start

- Review [1.1 What Is a Recommender System](../part1-introduction/recommender-system-basics.md), [2.3 Two towers](../part2-retrieval/two-tower.md) and [3.2 Feature crossing](../part3-ranking/feature-crossing.md). Separate candidate generation from scoring.
- [11.1 Project goals](./project-intro.md) and [11.2 System architecture](./project-architecture.md) introduce a discriminative baseline for comparison with the generative approaches in the previous chapters.
- **Try the lab first with Python 3.10+ and NumPy.** Put the `# lab` snippets from [11.3 Offline pipeline](./offline-pipeline.md) and [11.4 Online pipeline](./online-pipeline.md) into one file in reading order. Run it to see three lines of output. Remove the new matrix and predict which version the next request will use.
- [11.5 Frontend](./frontend.md) and [11.6 Deployment](./deployment.md) walk through a larger application. To run the full system, use the upstream `web_project/` in `datawhalechina/fun-rec` with its dependencies in a separate local environment. Check the paths and interfaces in your revision. The teaching excerpts omit some application code.

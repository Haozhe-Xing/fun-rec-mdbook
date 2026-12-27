<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~30 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# Offline Pipeline

> Finish [11.2](./project-architecture.md) first — the offline data flow and component boundaries. This section turns those five stages into code: feature engineering → model training → embedding generation → feature ingestion → model deployment.

At 12:30, can you sample a film that first appeared at 13:00 as a negative? Follow one rating from a training example to the files that the service loads.

After reading this chapter, you will be able to:

- Describe the offline directory layout and how `pipeline.py` orchestrates the modules
- Build YouTubeDNN sequential samples with a **sliding window**, and understand the details of left-padding and 1-based encoding
- Build preference labels from prior history and distinguish a low rating from a missing rating
- Write the code for **item embedding precomputation + normalization** after YouTubeDNN training, and explain why it matters
- Describe the Redis feature writes (Hash/List + Pipeline) and the model deployment (version pointer) implementations
- Work through 5 tiered practice problems to consolidate the engineering essentials

---

## 11.3.0 Code Structure

The following layout follows the responsibilities in `web_project/backend/offline/`. Configuration and training snippets with ellipses are excerpts. The Python blocks marked `# lab` here and in [11.4](./online-pipeline.md) form a small experiment. Put them in one file in reading order. You need Python 3.10+ and NumPy, with no movie dataset, database or training framework.

```
offline/
├── pipeline.py                     # pipeline entry point
├── config.py                       # configuration management
├── feature/                        # feature engineering
│   ├── preprocess_retrieval.py     # feature processing for the retrieval model
│   └── preprocess_ranking.py       # feature processing for the ranking model
├── training/                       # model training
│   ├── train_retrieval.py          # retrieval model training
│   └── train_ranking.py            # ranking model training
└── storage/                        # storage & deployment
    ├── redis_ingest.py             # feature ingestion
    └── local_deploy.py             # model deployment
```

![Offline pipeline: feature engineering → training → embedding generation → ingestion → deployment, modular and runnable on demand](../images/part11-offline-pipeline.svg)

The whole flow is orchestrated by `pipeline.py`, which supports running selected steps on demand:

```python
import argparse
def main():
    parser = argparse.ArgumentParser(description="FunRec Offline Pipeline")
    parser.add_argument("--steps", type=str, default="all")
    args = parser.parse_args()

    steps = args.steps.split(",")
    if "all" in steps:
        steps = ["retrieval_preprocess", "ranking_preprocess",
                 "retrieval_training", "ranking_training",
                 "ingest", "deploy"]

    if "retrieval_preprocess" in steps:
        run_retrieval_preprocessing()
    if "ranking_preprocess" in steps:
        run_ranking_preprocessing()
    if "retrieval_training" in steps:
        run_retrieval_training()
    if "ranking_training" in steps:
        run_ranking_training()
    if "ingest" in steps:
        ingest_to_redis()
    if "deploy" in steps:
        deploy_local()
```

This modular design makes debugging easy: you can retrain only the ranking model without touching retrieval. Configuration is centralized in `config.py`, using environment variables to switch data paths and service addresses:

```python
import os
from pathlib import Path

class Config:
    # data paths
    TEMP_DIR = Path(os.environ["FUNREC_PROCESSED_DATA_PATH"]) / "web_project"
    DATASET_DIR = Path(os.environ["FUNREC_RAW_DATA_PATH"])

    # feature engineering parameters
    MAX_SEQ_LEN = 10      # max length of the history sequence
    EMB_DIM = 16          # embedding dimension
    NEG_SAMPLE_SIZE = 20  # number of negative samples

    # training parameters
    BATCH_SIZE = 128
    EPOCHS = 3
    LEARNING_RATE = 0.001

    # storage service configuration
    DEPLOY_DIR = TEMP_DIR / "deployed_models"  # model deployment directory
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
```

---

## 11.3.1 Feature Engineering

The same film appears in two tasks. Retrieval predicts which film will be rated next. Ranking compares preferences. Both tasks need a prediction time.

### Loading the Raw Data

[MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) records users, movies, ratings and timestamps. Ratings are whole stars from 1 to 5. The three `.pkl` files below are project conversions. Only load trusted local files. The source has no impression log, so a missing rating cannot establish that someone saw a film and declined to click.

```python
import pandas as pd

def load_raw_data():
    df_movies = pd.read_pickle(config.DATASET_DIR / "movies.pkl")
    df_ratings = pd.read_pickle(config.DATASET_DIR / "ratings.pkl")
    df_users = pd.read_pickle(config.DATASET_DIR / "users.pkl")
    return df_movies, df_ratings, df_users
```

### Feature Processing for the Retrieval Model

**Mark the time boundary first.** Use the 12:30 prediction time from Part 7. The train/test cutoff comes later. Lin gave films 10, 20 and 30 three stars each. At 12:30 Lin gives film 40 two stars. At 13:00 Lin gives film 50 five stars. This is the first rating for film 50 in the entire log. Without a catalog history, use first appearance as a conservative proxy for availability.

Cover all entries from 12:30 onward. Write down Lin’s history, personal mean and negative pool. Assume one other user had already rated film 60, and there were no other records.

![Before 12:30 the catalog contains 10, 20, 30 and 60. The mean is 3. Only 60 is unrated by Lin. Film 50 first appears at 13:00 and cannot enter this example.](../images/part11-time-boundary.svg)

**One example, then one batch.** Lin’s history is `[10, 20, 30]`, the mean is 3, and only 60 is eligible as an unrated film. Compute every example at a timestamp before adding any of that batch to history. Use a fixed three-star prior for an empty history.

```python
# lab · time
from collections import defaultdict
from itertools import groupby
import random

def examples(rows, cutoff, seed=42):
    # (timestamp, user_id, movie_id, stars)
    rows = list(rows)
    if any(t is None or not 1 <= stars <= 5 for t, _, _, stars in rows):
        raise ValueError("missing timestamp or invalid rating")
    history, totals, catalog = defaultdict(list), defaultdict(float), set()
    rng = random.Random(seed)
    for t, group in groupby(sorted(rows), key=lambda r: r[0]):
        batch = list(group)
        for _, user, movie, stars in batch:
            past = history[user]
            mean = totals[user] / len(past) if past else 3.0
            label = int(stars >= mean - 1)
            pool = sorted(catalog.difference(past).difference({movie}))
            negatives = rng.sample(pool, min(3, len(pool))) if label and t < cutoff else []
            yield {"split": "train" if t < cutoff else "test",
                   "time": t, "user": user, "movie": movie,
                   "history": past[-10:], "baseline": mean,
                   "liked": label, "sampled": negatives}
        for _, user, movie, stars in batch:
            history[user].append(movie)
            totals[user] += stars
            catalog.add(movie)
```

Use a list of rows with integer timestamps and IDs. Ties enter history in user and movie ID order for reproducibility, with no inferred order within a second. Train before the global `cutoff` and test from that instant onward. Reject missing timestamps. In this rolling evaluation the model and vocabulary stay fixed while past test events can inform subsequent predictions. For one prediction batch, freeze history at the cutoff.

The small example rebuilds the pool for clarity. At scale maintain an available catalog and a set of rated items per user. Popularity and movie means must also stop before prediction time. A first appearance can be a target even though the item was absent from the candidate catalog. Report such cold items and catalog coverage separately.

**A code is a lookup value. A row is a position.** Fit vocabularies only on training IDs. Movies 10 and 20 can have codes 1 and 2 while occupying rows 0 and 1 of the export. Missing values and unseen categories get 0. A missing field dictionary is a packaging error.

```python
# lab · vocab
def make_vocab(samples):
    train = [r for r in samples if r["split"] == "train"]
    return {field: {str(v): i for i, v in enumerate(
                sorted({r[key] for r in train}), start=1)}
            for field, key in [("user_id", "user"), ("movie_id", "movie")]}

def encode(vocab, field, value):
    table = vocab[field]
    return 0 if value is None else table.get(str(value), 0)

def padded_history(vocab, history, width=10):
    ids = [encode(vocab, "movie_id", x) for x in history[-width:]]
    return [0] * (width - len(ids)) + ids
```

Use decimal strings for ID keys so JSON round trips preserve lookups. Encode before padding. For next-rated-item retrieval train on rows with history. Ranking can use first ratings too. With codes 1, 2 and 3, left-padding `[10,20,30]` to width five gives `[0,0,1,2,3]`. Mask zeros out of the mean. Use cold start for an empty history.

![Feature engineering: categorical encoding starts at 1, sliding window builds samples, left padding fixes length](../images/part11-feature-engineering.svg)

### Feature Processing for the Ranking Model

**Can two stars count as positive?** In this teaching rule, set `liked = 1` when the rating is at least `historical mean − 1`. Lin meets the two-star threshold exactly. Change Lin’s 13:00 rating from 5 to 1 and the threshold at 12:30 stays at 2. The all-time mean would shift that threshold from 2.2 to 1.4 and reverse an earlier label.

This lenient proxy can count a film the user disliked as positive. Define the target behavior before comparing thresholds.

| Training record | Treatment | Evidence |
|---|---|---|
| Rating below the threshold | Keep the row with label 0 | Observed proxy negative |
| Available film with no rating by this user | Sample up to three per positive and label 0 | Weak evidence. The user may never have seen it. |
| Impression without a click in a fixed window | Absent here | Requires impression and click logs |

An all-five-star user has no observed negatives. From a pool of `{60,70}`, take both. A first rating of one star falls below the prior threshold of two, so it earns label 0 with no further sampling. At 12:30 Lin can sample only 60, once. A prior model can mine high-scoring unrated films for harder cases, still with a risk of false negatives.

```python
# lab · ranking
def ranking_rows(samples):
    for r in samples:
        if r["split"] != "train":
            continue
        yield r["user"], r["movie"], r["liked"]
        for other in r["sampled"]:
            yield r["user"], other, 0
```

The 1 to 3 ratio caps **additional sampled negatives** per positive. Low ratings count separately. Evaluate ranking on actual ratings, keeping sampled negatives out of the observed labels. Retrieval uses its own class sampler.

---

## 11.3.2 Retrieval Model Training (YouTubeDNN)

In [2.3 Two Towers](../part2-retrieval/two-tower.md), the user and item towers each produce a vector. Their dot product gives a retrieval score.

**Model configuration** highlights:

```python
model_config_dict = {
    "features": {
        "emb_dim": 16, "max_seq_len": 10, "task_names": ["movie_id"],
        "features": [
            {"name": "user_id", "group": ["user_dnn"], "vocab_size": ...},
            {"name": "movie_id", "group": ["target_item"], "vocab_size": ...},
            {"name": "hist_movie_id", "emb_name": "movie_id",           # ← KEY LINE: history and target share the embedding
             "group": ["raw_hist_seq"], "combiner": "mean", "vocab_size": ...},
        ]
    },
    "training": {
        "build_function": "funrec.models.youtubednn.build_youtubednn_model",
        "model_params": {"emb_dim": 16, "neg_sample": 20, "dnn_units": [64, 32]},
        "loss": "sampledsoftmaxloss", "batch_size": 128, "epochs": 3,  # ← KEY LINE: Sampled Softmax handles the large vocabulary
    },
}
```

The history and target share the movie vocabulary. Divide the pooled sum by the valid count so two padding slots do not dilute three real vectors. Retrieval samples comparison classes from the training vocabulary, here with a setting of 20 independent of ranking. When replaying a historical catalog, restrict that sampler to films available at each event as well.

**The training flow** is wrapped in `run_retrieval_training`:

```python
def run_retrieval_training():
    train_eval_samples = pickle.load(open(config.TRAIN_DATA_PATH, "rb"))
    feature_dict = pickle.load(open(config.FEATURE_DICT_PATH, "rb"))
    ...
    models = train_model(cfg.training, feature_columns, processed_data)
    metrics = evaluate_model(models, processed_data, cfg.evaluation, feature_columns)
    print(build_metrics_table(metrics))
    user_model = models[1]
    item_model = models[2]
    user_model.save(config.SAVED_MODELS_DIR / "user.keras")
    item_model.save(config.SAVED_MODELS_DIR / "item.keras")
```

YouTubeDNN returns three models: the full model, the user tower, and the item tower. Online you need only the user tower (to compute user vectors in real time) plus the precomputed item vectors (produced by the item tower).

**Export item vectors.** Use the [native Keras 3 format](https://keras.io/guides/migrating_to_keras_3/). Serve the user tower and ranker. Keep the item tower offline to generate the matrix. Match dependencies and register custom layers on both sides.

```python
# lab · vectors
import numpy as np

def unit_rows(values):
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("expected a nonempty matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("nonfinite or zero vector")
    return matrix / norms

def export_vectors(item_model, vocab):
    ids = np.array(sorted(map(int, vocab["movie_id"])))
    codes = [encode(vocab, "movie_id", movie) for movie in ids]
    output = item_model.predict({"movie_id": np.array(codes)}, verbose=0)
    vectors = unit_rows(output)
    if len(ids) != len(vectors):
        raise ValueError("one row per film required")
    return ids, vectors
```

Keep `ids` and `vectors` in matching order. With only film vectors normalized, the user vector’s length still scales the score. Normalize both sides to compute cosine similarity as a dot product.

![YouTubeDNN training: user tower/item tower + Sampled Softmax; item vectors precomputed offline and normalized](../images/part11-training-recall.svg)

---

## 11.3.3 Ranking Model Training (DeepFM)

[3.2 Feature Crossing](../part3-ranking/feature-crossing.md) describes how DeepFM sums the linear and pairwise FM contributions with the DNN output. A sigmoid yields a relative preference score.

**Model configuration** needs no tower separation — all features feed the same input:

```python
model_config_dict = {
    "features": {
"emb_dim": 16, "task_names": ["liked"],
        "features": [
            {"name": "user_id", "group": ["deepfm", "linear"], "vocab_size": ...},  # ← KEY LINE: the same feature feeds both groups
            {"name": "movie_id", "group": ["deepfm", "linear"], "vocab_size": ...},
            ...
        ]
    },
    "training": {
        "build_function": "funrec.models.deepfm.build_deepfm_model",
        "model_params": {"dnn_units": [128, 64, 32], "dropout_rate": 0.1},
        "loss": ["binary_crossentropy"], "metrics": ["binary_accuracy", "AUC"],
"batch_size": 128, "epochs": 3,
    },
}
```

The `group` field assigns each feature: `deepfm` participates in FM second-order crossings, `linear` in first-order linear terms. Putting a feature in both lets the model learn both first-order effects and second-order interactions.

The lab ranker uses only user and movie IDs. Save the vocabulary and order of any extra fields such as genre. For tuning, hold out the last part of the training period and refit the vocabulary using only earlier rows. Reserve the test set for final evaluation.

```python
def run_ranking_training():
    models = train_model(cfg.training, feature_columns, processed_data)
    main_model = models[0]
    main_model.save(config.SAVED_MODELS_DIR / "ranker.keras")
```

**How do you read AUC?** Compare a random positive and negative. Award 1 if the positive ranks higher, half for a tie and zero otherwise. The average over pairs gives empirical AUC. It is undefined with only one class. Report the evaluation period and label rule because changing the negative source changes the comparison.

![DeepFM shares inputs across parallel FM and DNN branches, then adds the scores before the sigmoid.](../images/part11-training-ranking.svg)

---

## 11.3.4 Feature Ingestion and Model Deployment

After training, the outputs must be deployed to storage the online side can reach: Redis for user features, the shared directory for model files.

### Writing Features to Redis

Assume every rated film appears in the movie table with a pipe-delimited `genres` string. Counting genres across ratings measures contact with that genre. A user can rate a genre frequently and dislike it.

```python
def ingest_to_redis():
    r = redis.Redis.from_url(config.REDIS_URL, decode_responses=True)
    df_movies, df_ratings, df_users = load_raw_data()

    pipeline = r.pipeline()
    for n, (_, row) in enumerate(df_users.iterrows(), start=1):
        user_id = row['user_id']
        key = f"user:{user_id}:profile"
        profile_data = {"gender": row["gender"], "age": row["age"],
                        "occupation": row["occupation"], "zip_code": row["zip_code"]}
        pipeline.hset(key, mapping=profile_data)                     # ← KEY LINE: user profile stored as a Hash
        if n % 1000 == 0:
            pipeline.execute()                                       # ← KEY LINE: batch execution to reduce network round trips
    pipeline.execute()

    # behavior history (List) + preferred genres (top 3, written back to the profile)
    df_ratings.sort_values(["timestamp", "user_id", "movie_id"], inplace=True)
    from collections import Counter
    genres = df_movies.set_index("movie_id")["genres"].to_dict()
    grouped = df_ratings.groupby("user_id")
    for user_id, group in grouped:
        history_key = f"user:{user_id}:history"
        movie_ids = group["movie_id"].tolist()
        pipeline.delete(history_key)
        for i in range(0, len(movie_ids), 1000):
            chunk = movie_ids[i:i+1000]
            pipeline.rpush(history_key, *chunk)                      # ← KEY LINE: behavior sequence stored as a List, preserving time order
        all_genres = (g for mid in movie_ids for g in genres[mid].split("|") if g)
        top_3 = [g for g, c in Counter(all_genres).most_common(3)]
        pipeline.hset(f"user:{user_id}:profile", "frequent_genres", ",".join(top_3))
    pipeline.execute()
```

Store profiles in hashes and append events to lists with `RPUSH`. Batching cuts round trips. This example is for initial import only. Rebuilding a live list can overwrite new events, so prepare a separate snapshot and replay updates. The newest event is on the right.

### Publish and roll back a complete release

Suppose film 20 moves from row 1 in v1 to row 0 in v2. A v2 mapping paired with a v1 matrix would select the wrong movie. Store these five files together with a manifest that records the release, shape and a checksum for each file.

```text
deployed_models/
  active.json                 {"version": "v1"}
  v1/
    manifest.json
    user.keras       ranker.keras
    movie_ids.npy    item_embeddings.npy
    vocab.json
```

**Write the files before changing the pointer.** Assume one publisher and positive version numbers such as `v1` and `v2`. Use files from the same trusted export. Never overwrite a completed release.

```python
# lab · release
from pathlib import Path
import hashlib
import json
import re
import shutil

FILES = ("user.keras", "ranker.keras", "movie_ids.npy",
         "item_embeddings.npy", "vocab.json")

def release_dir(root, version):
    if not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError("invalid release name")
    return Path(root) / version

def checksums(folder):
    return {f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
            for f in FILES}

def publish(root, version, models, vocab, ids, vectors):
    folder = release_dir(root, version)
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("user.keras", "ranker.keras"):
        shutil.copyfile(Path(models) / name, folder / name)
    np.save(folder / "movie_ids.npy", ids, allow_pickle=False)
    np.save(folder / "item_embeddings.npy", vectors, allow_pickle=False)
    (folder / "vocab.json").write_text(json.dumps(vocab))
    manifest = {"version": version, "shape": list(vectors.shape),
                "fields": ["user_id", "movie_id"], "files": checksums(folder)}
    (folder / "manifest.json").write_text(json.dumps(manifest))

def activate(root, version):
    folder = release_dir(root, version)
    if not (folder / "manifest.json").is_file():
        raise ValueError("unpublished version")
    temp = Path(root) / "active.tmp"
    temp.write_text(json.dumps({"version": version}))
    temp.replace(Path(root) / "active.json")
```

![Switch to v2 only after its files pass validation. A missing matrix leaves v1 serving requests.](../images/part11-deploy.svg)

After `publish`, preflight the bundle with `read_release` in [11.4](./online-pipeline.md), then call `activate`. Replacing the pointer on the same filesystem gives readers an old or new complete file. Each process must still read it and validate the bundle. Checksums catch changes after publication. Verify predictions on known examples to detect mismatched training outputs.

---

## Common mistakes in 11.3

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Compute a global mean first | 13:00 changes a 12:30 label | Time leakage | Predict a whole timestamp before updating |
| 2 | Treat codes as rows | Use code 2 in a two-row matrix | Rows start at 0 | Map the original ID to its row |
| 3 | Normalize only the film | A user vector of length 3 scores 3 | Norm still matters | Normalize both sides |
| 4 | Interpret missing ratings as skipped clicks | An unseen film gets label 0 | No impression evidence | Separate samples from observations |
| 5 | Replace only the model | New vocabulary, old matrix | Version mismatch | Validate a whole release before switching |
| 6 | Row-by-row Redis writes | hset in a loop without batching | Network round trips explode; writes crawl | Batch with a pipeline |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Modular pipeline | pipeline.py orchestrates by step; each runs individually | Easy debugging and incremental updates |
| Sliding-window samples | first $k$ predict $k+1$; left padding fixes length | Simulates the real "predict the next one" task |
| Temporal split | Train before a global cutoff, replay one event at a time | Limit what each prediction can see |
| Item vectors | Export vectors together with original IDs | Avoid repeated inference |
| Negatives | Sample up to three more per positive | Track low and absent ratings separately |
| Redis and release folders | Update profiles and histories, version the model bundle | Keep serving an old release if the new one fails |

### Common questions

**Q1: Why save the user tower and the item tower separately for retrieval?**
> A: Online needs only the user tower (real-time user vectors) and the precomputed item vectors (generated offline in batch). The item tower itself isn't used online, but it produces the vectors offline — so both are archived for retraining.

**Q2: Why define labels as "personal mean − 1" instead of an absolute threshold?**
> Some people usually give five stars, others three. A personal mean reflects that difference. The one-star allowance is a modeling choice to compare on validation data.

**Q3: What does the active.json version pointer solve?**
> It names the desired version. The service must detect a change, validate the bundle and replace the live object. Rollback follows the same steps.

### Connections to Later Chapters

- **2.3 (two-tower)** explains the YouTubeDNN structure and Sampled Softmax.
- **3.2 (DeepFM)** explains the FM+DNN structure and AUC evaluation.
- **11.2** gives the offline data flow and component boundaries.
- **11.4** consumes this section's item vectors, encoders, and models.
- [11.6](./deployment.md) shows how to check paths in a full deployment.

---

## Practice Problems

**Problem 11.3.1 — Why the Temporal Split Matters** 🟢 Easy

After a time split, can you join all-time means back into training? Use Lin’s 12:30 rating to explain.

<details>
<summary>Show solution</summary>

**Answer**　No. Including the future five-star rating moves the threshold from 2 to 2.2 and flips the two-star label. The split controls which rows train the model. Also control what goes into each row. Leakage can inflate metrics, though its direction is not guaranteed.

</details>

---

**Problem 11.3.2 — The Role of Left Padding** 🟢 Easy

Why left padding rather than right padding? If a user's history is [A,B,C] (chronological) and `MAX_SEQ_LEN=5`, what is the sequence after left padding?

<details>
<summary>Show solution</summary>

**Answer**　`[0,0,A,B,C]`. The last slot always holds the latest film. Mask both zeros and divide by three for mean pooling. Left padding alone gives the newest film no extra weight.

</details>

---

**Problem 11.3.3 — Normalizing Item Vectors** 🟡 Medium

If only the item vector $v$ is normalized and the user vector $u$ has length 3, can their dot product reach 3? What if you normalize both?

<details>
<summary>Show solution</summary>

**Answer**　Yes, for aligned vectors. Since $u^\top v=\|u\|\|v\|\cos\theta$, the first range is $[-3,3]$, the second $[-1,1]$. A zero vector has no direction. Handle it before division.

</details>

---

**Problem 11.3.4 — The Negative Ratio** 🟡 Medium

What changes if the ranking sampler takes up to ten negatives instead of three? What if you also remove low ratings and train binary cross-entropy on positives alone?

<details>
<summary>Show solution</summary>

**Answer**　More samples increase computation and change the training class balance. Compare both settings on the same validation set. For all positives, each loss is $-\log p$, so pushing every score toward 1 reduces the loss. Retrieval’s sampled softmax has its own sampler, independent of this ranking setting.

</details>

---

**🏆 Challenge: Design a Hot Update** 🔴 Hard

Suppose the online DeepFM model must be upgraded to v2 — no downtime allowed, and rollback must be possible. Based on the active.json mechanism, describe what the offline side and the online side each need to do (within 150 words).

<details>
<summary>Hint</summary>

Publish v2 with the matching ranking resources. Preflight it and update the pointer. Each process validates v2 before switching. In-flight requests keep v1. On failure keep v1 and alert. For rollback, point back to v1 and check each process’s actual version.

</details>

<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~34 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# The Online Pipeline

> Read [11.3](./offline-pipeline.md) first and make sure you understand what the offline stage produces (item embeddings, encoders, user tower / ranking model). This section consumes those artifacts and turns requests into recommendation lists.

Lin’s latest rating is for movie 20. The service holds two vector rows. Should it use row 0, row 1, or film code 2? Follow a single request to see where each number comes from.

After reading this chapter, you will be able to:

- Describe how `RecommendationPipeline` and `PipelineConfig` wire the full pipeline together
- Explain the cold start detection threshold and the UCB exploration-exploitation formula, and write the score computation and state update code
- Describe the three retrieval routes (YouTubeDNN / I2I / preferred genres) and **Snake Merge** fusion
- Write DeepFM batch ranking, feature encoding reuse, async execution, and fallback strategies
- Check genre and decade limits together and explain why a short list may be necessary
- Work through 5 tiered practice problems

---

## 11.4.0 Code Structure

The online code lives in `web_project/backend/online/`:

```
online/
├── pipeline.py               # Main recommendation flow
├── cold_start/               # Cold start handling
│   ├── detector.py           # Cold start detection
│   ├── service.py            # Cold start service
│   ├── ucb_genre.py          # UCB genre exploration
│   └── preferred_genre.py    # Preferred-genre strategy
├── recall/                   # Multi-route retrieval
│   ├── service.py            # Retrieval service and fusion
│   ├── youtubednn.py         # YouTubeDNN retrieval
│   ├── item_based.py         # Item similarity retrieval
│   └── trending.py           # Trending retrieval
├── ranking/                  # Ranking models
│   ├── service.py            # Ranking service
│   └── deepfm.py             # DeepFM ranking
└── reranking/                # Re-ranking strategies
    ├── service.py            # Re-ranking service
    └── dispersion.py         # Dispersion strategy
```

Continue with the `# lab` code from [11.3](./offline-pipeline.md). The 200 ms target covers the whole request. Actual latency depends on hardware, concurrency and cache state.

Lin has six ratings and the cold-start threshold is five. Which route will this request take? If three routes each submit 50 movie IDs with some overlap, are 100 distinct candidates guaranteed?

<iframe title="Trace a movie request and count the candidates at each stage" src="../viz/part11-request-flow.html?embed&vizId=part11-request-flow" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

Since 6 ≥ 5, take the regular path. If all three routes submit the same 50 films, only 50 survive deduplication. Retrieval accepts up to 100, ranking keeps at most 20 and re-ranking may return fewer.

This application excerpt assumes service factories, providers and private methods. Each request captures a single validated bundle for both retrieval and ranking.

```python
class RecommendationPipeline:
    def __init__(self):
        self.recall_service = get_recall_service()
        self.ranking_service = get_ranking_service()
        self.reranking_service = get_reranking_service()
        self.cold_start_service = get_cold_start_service()

    async def recommend(self, user_features, bundle, item_features_provider, config):
        if len(user_features["hist_movie_ids"]) < config.cold_start_threshold:
            return await self._cold_start_recommend(
                user_features, item_features_provider, config.ranking_top_k)
        candidates = await self._recall(user_features, config.recall_top_k, bundle)
        ranked, strategy = await self._rank(
            user_features, candidates, item_features_provider, config.ranking_top_k, bundle)
        return RecommendationResult(
            items=disperse(ranked), is_cold_start=False, ranking_strategy=strategy
        )
```

`PipelineConfig` centrally controls each stage's behavior:

```python
from dataclasses import dataclass

@dataclass
class PipelineConfig:
    recall_top_k: int = 100
    ranking_top_k: int = 20
    cold_start_threshold: int = 5
```

---

## 11.4.1 Cold Start Detection and Handling

A user without history has no seed for item-to-item retrieval. Start with stated preferences or popular films. Add exploration as evidence accumulates.

**Cold start detection** is straightforward — a user whose interaction history is shorter than the threshold counts as a cold start user:

```python
from typing import Any, Dict

class ColdStartDetector:
    def __init__(self, threshold: int = 5):
        self.threshold = threshold
    def is_cold_start(self, user_features: Dict[str, Any]) -> bool:
        hist_movie_ids = user_features.get("hist_movie_ids", [])
        if not hist_movie_ids:
            return True
        return len(hist_movie_ids) < self.threshold             # ← KEY LINE: interaction count < threshold → cold start
```

The threshold is a trade-off: too low, and users enter the normal flow before their preferences have stabilized; too high, and users wait too long for personalization. The default is **5 interactions**.

**Three strategies** are managed uniformly by `ColdStartService`:

```python
class ColdStartService:
    def __init__(self):
        self.detector = ColdStartDetector(threshold=5)
        self.strategies = [
            UCBGenreStrategy(),        # Priority 1: UCB exploration
            PreferredGenreStrategy(),  # Priority 2: user preferences
            PopularRecentStrategy(),   # Priority 3: trending fallback
        ]
    async def recommend(self, user_features, top_k=20):
        applicable = [s for s in self.strategies if s.can_handle(user_features)]
        if user_features.get("genre_ucb"):
            allocations = self._get_ucb_weighted_allocation(applicable, top_k)
        elif user_features.get("preferred_genres"):
            allocations = self._get_preference_weighted_allocation(applicable, top_k)
        else:
            allocations = self._get_fallback_allocation(applicable, top_k)
        results = await asyncio.gather(*[self._run_strategy(s, user_features, k)
                                          for s, k in allocations if k > 0])
        return self._merge_results(results, top_k)
```

For a 20-film page, try 14 UCB slots when settled feedback exists, or 16 preference slots when only preferences exist. Use popularity for other slots and gaps, deduplicating the result. Start with popular films if neither signal exists.

![Three-tier cold start strategy: UCB exploration / preferred genres / trending fallback, with quotas allocated dynamically by available information](../images/part11-coldstart.svg)

**What does UCB count?** Ten recommendations produce a single rating. Counting only ratings would make this genre look as though it had been tried just once. Define a trial first.

Use new impression logs collected by the service. Assign each displayed card to one chosen primary genre. Settle each impression once after 24 hours. The last rating in the window earns its ten-point score divided by 10, with zero reward for silence. This objective reflects willingness to rate as well as satisfaction. Silence does not prove dislike. MovieLens alone cannot reconstruct these impression counts.

For this user, $n_g$ counts settled impressions of genre $g$, and $N=\sum_g n_g$. Try available genres with no settled trials first. For $n_g>0$, add an exploration bonus to the mean reward, with coefficient $c\ge 0$.

$$\mathrm{UCB}(g)=\bar r_g+c\sqrt{\frac{\ln(N+1)}{n_g}}$$

```python
# lab · exploration
import math

def settle(stats, genre, rating10):
    if rating10 is not None and not 1 <= rating10 <= 10:
        raise ValueError("expected 1 to 10 or None")
    n, reward = stats.get(genre, (0, 0.0))
    stats[genre] = n + 1, reward + (rating10 or 0) / 10

def choose_genre(stats, genres, c=1.0):
    if not genres:
        return None
    for genre in genres:
        if not stats.get(genre, (0, 0))[0]:
            return genre
    total = sum(n for n, reward in stats.values())
    def score(genre):
        n, reward = stats[genre]
        return reward / n + c * math.sqrt(math.log1p(total) / n)
    return max(genres, key=score)
```

Ten settled impressions with one ten-point rating give a mean reward of 1 ÷ 10 = 0.1. With no ratings the mean is 0 and the count is still ten. Untested genres take explicit priority even when another score exceeds 3.

In a service, deduplicate by impression ID and update counts and reward sums atomically for each user in `genre_ucb`. Track pending impressions to limit repeated exploration. The example breaks ties by input order. Preference retrieval can filter for an average of at least 6 out of 10 and at least 20 ratings in Elasticsearch.

---

## 11.4.2 Multi-Route Retrieval

Users with enough behavioral history enter the normal flow. The first stage is retrieval: quickly narrow candidates down from the full catalog.

**User-vector retrieval.** User 7 rated films `[10,20,30]` in that order. Encode the last ten events chronologically. The final slot sent to the tower contains the code for 30. Reuse the exported vocabulary without changing its order.

```python
# lab · retrieval
def nearest(bundle, vector, k, exclude=()):
    if k <= 0:
        return []
    scores = bundle.vectors @ unit_rows([vector])[0]
    blocked = set(exclude)
    ordered = (int(bundle.ids[i]) for i in np.argsort(-scores, kind="stable"))
    return [movie for movie in ordered if movie not in blocked][:k]

def by_user(bundle, user, history, k):
    inputs = {"user_id": np.array([encode(bundle.vocab, "user_id", user)]),
              "hist_movie_id": np.array([padded_history(bundle.vocab, history)])}
    vector = bundle.tower.predict(inputs, verbose=0)[0]
    return nearest(bundle, vector, k, history)
```

**Item-to-item retrieval.** Convert Redis `LRANGE` string values to integers first. With the newest event on the right, the seed is `history[-1]`. Film 20 has code 2 but row 1 in `[10,20]`. An unknown seed produces an empty route so other sources can fill the gap.

```python
# lab · seed
def by_item(bundle, history, k):
    if not history:
        return []
    row = bundle.row_for.get(history[-1])
    if row is None:
        return []
    return nearest(bundle, bundle.vectors[row], k, history)
```

A zero query vector fails the check in `unit_rows`. Log the route failure and continue with the remaining routes. The stored matrix is checked at load time. Both routes skip previously rated films.

**Preferred genres.** Retrieve popular films from the three genres the user rates most often. This route can include new movies outside the vector model.

**Snake Merge.** Wrap each ID in a record with `movie_id` and its source. Sweep A, B, C, C, B, A, reading at most one candidate per turn. Keep the first source and skip duplicate IDs.

```python
# lab · merge
def snake_merge(routes, top_k):
    streams = [iter(route) for route in routes]
    seen, result = set(), []
    while len(result) < top_k:
        advanced = False
        for stream in streams:
            item = next(stream, None)
            if item is None:
                continue
            advanced = True
            if item["movie_id"] not in seen:
                result.append(item)
                seen.add(item["movie_id"])
                if len(result) == top_k:
                    return result
        if not advanced:
            break
        streams.reverse()
    return result
```

Merge `A=[1,2]`, `B=[1,3]` and `C=[4,5]` with three slots. A supplies 1. B repeats 1. C supplies 4 and then 5 on the return sweep. The result `[1,4,5]` omits B’s unique candidate. Alternating turns can reduce domination by one route. A hard coverage rule needs quotas after deduplication and a policy for empty or overlapping routes and too few slots.

![Multi-route retrieval: three strategies in parallel + Snake Merge serpentine fusion with deduplication](../images/part11-multirecall.svg)

---

## 11.4.3 Precise Ranking (DeepFM)

Retrieval supplies the merged order. Score each pair using the same two fields as in training. For three candidates repeat user 7’s code three times and look up the three film codes separately. The model learns relative preferences from ratings and sampled negatives. Without impression logs and calibration, a score of 0.8 does not mean an 80% chance of a click.

```python
# lab · ranking inference
def rank(bundle, user, candidates, k):
    if not candidates or k <= 0:
        return []
    inputs = {
        "user_id": np.full(len(candidates), encode(bundle.vocab, "user_id", user)),
        "movie_id": np.array([encode(bundle.vocab, "movie_id", item["movie_id"])
                              for item in candidates])
    }
    raw = bundle.ranker.predict(inputs, verbose=0)
    scores = np.asarray(raw).reshape(-1)
    if scores.size != len(candidates) or not np.isfinite(scores).all():
        raise ValueError("expected one finite score per candidate")
    ranked = [dict(item, score=float(s)) for item, s in zip(candidates, scores)]
    return sorted(ranked, key=lambda item: -item["score"])[:k]
```

Score the batch in one call. In an asynchronous handler, run synchronous prediction with `await asyncio.to_thread(rank, bundle, user, candidates, k)`. Bound concurrency according to backend and memory limits. On inference failure, keep the merged order and mark the fallback. Raw scores from different routes may have different scales.

---

## 11.4.4 Diversity Re-ranking

Allow at most two action films in a row. After `[comedy, action]` you can still add one action film. Only two consecutive action films at the end block a third. For a limit of one, inspect only the last position.

Enrich each candidate with its primary `genre` and `decade`. Check both limits at each step so fixing one cannot break the other. Treat missing values as a single category per field.

```python
# lab · diversity
def allowed(prefix, item, limit, fields):
    if len(prefix) < limit:
        return True
    return all(any(old.get(f) != item.get(f) for old in prefix[-limit:])
               for f in fields)

def disperse(items, limit=2, fields=("genre", "decade")):
    if limit < 1:
        raise ValueError("limit must be positive")

    def extend(prefix, remaining, search):
        best = prefix
        for i, item in enumerate(remaining):
            if not allowed(prefix, item, limit, fields):
                continue
            tail = remaining[:i] + remaining[i+1:]
            trial = extend(prefix + [item], tail, search)
            if not search or len(trial) == len(items):
                return trial
            if len(trial) > len(best):
                best = trial
        return best

    return extend([], items, search=len(items) <= 8)
```

**Why return fewer items?** Every ordering of `[A,A,A]` needs one omission at limit two. Never append the rejected item at the end. For up to eight items, try placements in rank order and backtrack for a complete result or the first longest valid list. The worst case approaches factorial time. For longer lists take the first valid candidate greedily. This can miss a feasible full ordering. Enforce the limits and report any shortfall.

![A, B and C are comedies. Move drama D into third place, then place C fourth.](../images/part11-ranking-rerank.svg)

---

## 11.4.5 API Integration and Service Startup

### Load one complete release

Continue from [11.3](./offline-pipeline.md). Check the manifest, vocabulary, matrix and IDs. Load both models and run a tiny prediction to verify input fields and output dimensions. Only then make the new object available to requests.

```python
# lab · loader
from dataclasses import dataclass
from threading import Lock
import logging

@dataclass(frozen=True)
class Bundle:
    version: str
    vocab: dict
    ids: np.ndarray
    vectors: np.ndarray
    row_for: dict
    tower: object
    ranker: object

def read_release(root, version, load_model):
    folder = release_dir(root, version)
    meta = json.loads((folder / "manifest.json").read_text())
    fields = ["user_id", "movie_id"]
    if (meta["version"] != version or meta["fields"] != fields
            or meta["files"] != checksums(folder)):
        raise ValueError("release mismatch")
    vocab = json.loads((folder / "vocab.json").read_text())
    for name in fields:
        table = vocab[name]
        if (not isinstance(table, dict) or not table
                or not all(type(i) is int for i in table.values())
                or sorted(table.values()) != list(range(1, len(table)+1))):
            raise ValueError("invalid vocabulary")
    ids = np.load(folder / "movie_ids.npy", allow_pickle=False)
    vectors = np.load(folder / "item_embeddings.npy", allow_pickle=False)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or vectors.ndim != 2
            or list(vectors.shape) != meta["shape"] or len(ids) != len(vectors)
            or len(ids) != len(vocab["movie_id"])
            or set(map(str, ids)) != set(vocab["movie_id"])
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1)):
        raise ValueError("invalid movie export")
    ids.flags.writeable = vectors.flags.writeable = False
    bundle = Bundle(version, vocab, ids, vectors,
                    {int(movie): row for row, movie in enumerate(ids)},
                    load_model(folder / "user.keras"),
                    load_model(folder / "ranker.keras"))
    user = next(iter(vocab["user_id"]))
    by_user(bundle, user, [int(ids[0])], 1)
    rank(bundle, user, [{"movie_id": int(ids[0])}], 1)
    return bundle
```

Create one manager per process. Call `refresh()` at startup and on a timer. Serialize reloads while locking readers only for the reference lookup. A request that captured v1 keeps v1 throughout.

```python
# lab · reload
class RecallResourceManager:
    def __init__(self, root, load_model):
        self.root, self.load_model = Path(root), load_model
        self._current = None
        self._reload, self._access = Lock(), Lock()

    def snapshot(self):
        with self._access:
            return self._current

    def refresh(self):
        with self._reload:
            try:
                pointer = self.root / "active.json"
                desired = json.loads(pointer.read_text())["version"]
                active = self.snapshot()
                if active is not None and active.version == desired:
                    return True
                candidate = read_release(self.root, desired, self.load_model)
                if json.loads(pointer.read_text())["version"] != desired:
                    return False
            except Exception:
                logging.exception("release rejected")
                return False
            with self._access:
                self._current = candidate
            return True
```

Keep the last good object if a refresh fails. A failed first load leaves the process unready. Log failures, retry and monitor actual and desired versions. Assume a trusted publisher and read-only, uniquely named releases. Different processes can briefly serve different releases as they refresh.

### Try removing the v2 matrix

Use tiny stand-ins for the trained models and real temporary files. In this lab the `.keras` files contain only version strings for `fake_load`. Use the matching Keras loader for real exports.

```python
# lab · demo
from tempfile import TemporaryDirectory

class ToyModel:
    def predict(self, inputs, verbose=0):
        if "hist_movie_id" in inputs:
            return np.array([[1.0, 0.0]])
        return np.asarray(inputs["movie_id"]) / 3

def fake_load(path):
    if path.read_text() != path.parent.name:
        raise ValueError("wrong model version")
    return ToyModel()

def demo():
    with TemporaryDirectory() as tmp:
        source = Path(tmp)
        root = source / "deployed_models"
        vocab = make_vocab(examples([(1,7,10,3), (2,7,20,5)], cutoff=3))
        service = RecallResourceManager(root, fake_load)
        for version in ("v1", "v2"):
            for file in ("user.keras", "ranker.keras"):
                (source / file).write_text(version)
            ids = np.array([10, 20] if version == "v1" else [20, 10])
            vectors = np.eye(2) if version == "v1" else np.eye(2)[::-1]
            publish(root, version, source, vocab, ids, vectors)
            read_release(root, version, fake_load)
        for version in ("v1", "v2", "v1"):
            activate(root, version)
            if not service.refresh():
                raise RuntimeError(version)
            live = service.snapshot()
            print(live.version, live.row_for[20], by_item(live, [20], 1))

if __name__ == "__main__":
    demo()
```

In v2 the IDs and vectors swap rows together. Film 20 moves, but retrieves the same neighbor. Expect `v1 1 [10]`, `v2 0 [10]` and `v1 1 [10]`. Run again, moving the temporary v2 matrix aside before the second switch. The reload returns `False` and the demo raises an error. Inspect `service.snapshot().version` just before the exception. It should still be `v1`.

### Agree on the request and response

This [FastAPI request body](https://fastapi.tiangolo.com/tutorial/body/) example uses Pydantic 2. The application provides the router, authentication, movie lookup, pipeline and resource manager. The router prefix is `/api/recommendations`. Clients send counts to `POST /api/recommendations/recommend`. The authentication dependency supplies the identity.

```python
from fastapi import Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    top_k: int = Field(default=20, ge=1, le=50)
    recall_top_k: int = Field(default=100, ge=1, le=500)

@router.post("/recommend")
async def get_recommendations(request: RecommendRequest,
                              current_user=Depends(get_current_user)):
    if request.top_k > request.recall_top_k:
        raise HTTPException(422, "top_k exceeds recall_top_k")
    bundle = manager.snapshot()
    if bundle is None:
        raise HTTPException(503, "Recommendation service not ready")
    features = await build_user_features(current_user)
    config = PipelineConfig(recall_top_k=request.recall_top_k,
                            ranking_top_k=request.top_k)
    result = await get_pipeline().recommend(
        features, bundle, item_features_provider, config)
    items = result.items[:request.top_k]
    movies = await item_features_provider([x["movie_id"] for x in items]) if items else {}
    return {
        "recommendations": [
            {**movies[x["movie_id"]], "movie_id": x["movie_id"],
             "score": x.get("score"), "recall_type": x.get("recall_type")}
            for x in items if x["movie_id"] in movies
        ],
        "is_cold_start": result.is_cold_start,
        "ranking_strategy": result.ranking_strategy,
    }
```

Example request

```json
{"top_k": 1, "recall_top_k": 100}
```

Example response. The provider returns public movie fields keyed by integer IDs. An empty result still has a `recommendations` array.

```json
{
  "recommendations": [
    {"movie_id": 10, "title": "Orbit", "score": 0.8, "recall_type": "i2i"}
  ],
  "is_cold_start": false,
  "ranking_strategy": "DeepFM"
}
```

Debug one condition at a time. The auth dependency returns 401 for a missing or invalid identity. Invalid counts or an extra `user_id` yield 422. An unready first release yields 503. Check process liveness separately from model readiness.

---

## Common mistakes in 11.4

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Refit the vocabulary online | IDs shift | The same code now identifies a different movie | Reuse the release vocabulary |
| 2 | Arbitrary cold start threshold | Threshold = 50 | Users wait too long for personalization | Default 5, tune per business |
| 3 | Single retrieval route, no fusion | Only embedding retrieval | Insufficient coverage/diversity | Multi-route + Snake Merge |
| 4 | Compare raw scores across routes | Popularity competes with cosine | Different scales | Preserve the merged order on fallback |
| 5 | Append leftovers | Three consecutive repeats | Skips final checks | Allow a shorter list and record the shortfall |
| 6 | Switch a partial release | Mixed versions | Inconsistent resources | Validate the complete bundle first |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Pipeline | Capture one bundle per request | Avoid mixing versions |
| UCB | Settled impressions and rewards | Distinguish untried genres from trials without ratings |
| Retrieval | Sweep and deduplicate | Give each route a turn |
| Ranking | Batch preference predictions | Keep merged order on failure |
| Re-ranking | Check genre and decade together | Limit repeated runs |
| Resource manager | Detect and validate releases | Keep a working fallback |

### Common questions

**Q1: How was the cold start threshold of 5 chosen?**
> A: It's an empirical value. Too low, and users enter the normal flow before preferences stabilize (retrieval/ranking are still weak); too high, and users wait too long for personalization. Tune it to your interaction density — lower for high-frequency scenarios, higher for low-frequency ones.

**Q2: How is Snake Merge different from naive concatenation with dedup?**
> Concatenation exhausts one route first. Snake Merge alternates, but a route can supply only duplicates or lose its turn when all slots fill.

**Q3: Why not just raise an error when the ranking model dies?**
> If retrieval succeeded, keep the merged candidates and mark the fallback. Return 503 if no initial release is usable.

### Connections to Later Chapters

- **11.3** provides item embeddings, encoders, and models — the inputs for all online retrieval/ranking.
- **2.3 (two-tower)** and **3.2 (DeepFM)** are the algorithmic basis of the retrieval and ranking models.
- **4.2 (diversity re-ranking)** explains the theoretical motivation for dispersion strategies; this project is an instance of it.
- The recommendation API used in **11.5** calls this section's `pipeline.recommend`.
- **11.6** discusses how to run this entire online service stably in containers.

---

## Practice Problems

**Problem 11.4.1 — Cold Start Determination** 🟢 Easy

A user's watch history is `[101, 202, 303]` (3 movies) and `cold_start_threshold=5`. What does `is_cold_start` return? What if they rate 3 more movies (6 total)?

<details>
<summary>Show solution</summary>

**Answer:** 3 < 5 → returns True (cold start). With 6 total, 6 >= 5 → returns False (normal flow).

**Key points:**
- The threshold comparison is "fewer than the threshold means cold start."
- Users transition naturally to the normal flow as behavior accumulates.

</details>

---

**Problem 11.4.2 — UCB Exploration Term** 🟢 Easy

Genre A has 100 settled impressions and B has 2. With $c>0$, which has the larger exploration bonus?

<details>
<summary>Show solution</summary>

**Answer**　B. Both share the factor $c\sqrt{\ln(N+1)}$. B’s bonus is $\sqrt{100/2}=\sqrt{50}$ times that of A. An untried genre takes priority without division.

</details>

---

**Problem 11.4.3 — Snake Merge Order** 🟡 Medium

Three retrieval routes A, B, C return candidates [a1,a2], [b1,b2], [c1,c2] respectively, with top_k=4 and no duplicate movie_ids across routes. What are the first 4 items (after dedup) of the Snake Merge result, in order?

<details>
<summary>Show solution</summary>

**Answer:** The order is A→B→C→C→B→A…. Take a1,b1,c1, then swing back through C for c2. The first 4 = [a1, b1, c1, c2].

**Key points:**
- The sweep reverses at each end. A duplicate ID still consumes a turn.
- Dedup avoids cross-route duplicates entering ranking.

</details>

---

**Problem 11.4.4 — Encoding Consistency** 🟡 Medium

Given a user vocabulary of `{"7": 1, "9": 2}`, what does `encode` return for integer 9, string `"9"` and unseen ID 12?

<details>
<summary>Show solution</summary>

**Answer**　2, 2 and 0. Convert to a string key before looking up the code. Reject the release if the entire user vocabulary is missing.

</details>

---

**🏆 Challenge: Design a Fallback Chain** 🔴 Hard

An old bundle works but a new bundle fails to load. The old ranker then fails on one request. How do you handle each event?

<details>
<summary>Hint</summary>

Keep the old release and log the failed version. If one ranking call fails, take the requested number of deduplicated candidates in merged order, re-rank them and mark the response as a fallback. Compare fallback outcomes with normal requests before deciding on a backup ranker.

</details>

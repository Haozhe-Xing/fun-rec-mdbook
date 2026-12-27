<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">约 34 分钟</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">进阶</span>
</div>

# 在线流水线

> 请先读完 [11.3](./offline-pipeline.md)，理解离线产出了什么（物品向量、编码器、用户塔/排序模型）。本节消费这些产出，把请求变成推荐列表。

小林的最新一条评分属于电影 20。服务器存了两行向量，该读第 0 行、第 1 行，还是编码为 2 的那一行？这一节从一条请求出发，追踪每个数字的来源。

读完本章，你将能够：

- 描述 `RecommendationPipeline` 与 `PipelineConfig` 如何串起全链路
- 解释冷启动检测阈值与 UCB 探索-利用公式，并写出分数计算与状态更新代码
- 描述三路召回（YouTubeDNN / I2I / 偏好类目）与 **Snake Merge** 融合
- 写出 DeepFM 批量排序、特征编码复用、异步执行与降级策略
- 同时检查类型和年代上限，解释无解时为何会少返回几部
- 完成 5 道分层练习题

---

## 11.4.0 代码结构

在线代码位于 `web_project/backend/online/`：

```
online/
├── pipeline.py               # 推荐主流程
├── cold_start/               # 冷启动处理
│   ├── detector.py           # 冷启动检测
│   ├── service.py            # 冷启动服务
│   ├── ucb_genre.py          # UCB 类型探索
│   └── preferred_genre.py    # 偏好类型策略
├── recall/                   # 多路召回
│   ├── service.py            # 召回服务与融合
│   ├── youtubednn.py         # YouTubeDNN 召回
│   ├── item_based.py         # 物品相似度召回
│   └── trending.py           # 热门召回
├── ranking/                  # 排序模型
│   ├── service.py            # 排序服务
│   └── deepfm.py             # DeepFM 排序
└── reranking/                # 重排策略
    ├── service.py            # 重排服务
    └── dispersion.py         # 打散策略
```

沿用 [11.3](./offline-pipeline.md) 的 `# lab` 代码。演示中 200 毫秒是整个请求的目标预算。真实延迟取决于机器、并发数和缓存状态。

小林已有 6 条评分，冷启动阈值为 5。先预测请求会走哪条路。若三路各交来 50 个电影 ID，有些还重复，最后能保证有 100 个不同的候选吗？

<iframe title="逐步跟踪一次电影推荐请求和候选数" src="../viz/part11-request-flow.html?embed&vizId=part11-request-flow" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

6 ≥ 5，走正常流程。如果三路提交的 50 部完全相同，去重后只有 50 部。召回上限 100，排序最多取 20，重排后可能更少。

这是服务编排示例。工厂、数据提供器和带下划线的方法由应用提供。每个请求只取一次已验证的模型包，召回与排序都用它。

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

`PipelineConfig` 集中控制各阶段行为：

```python
from dataclasses import dataclass

@dataclass
class PipelineConfig:
    recall_top_k: int = 100
    ranking_top_k: int = 20
    cold_start_threshold: int = 5
```

---

## 11.4.1 冷启动检测与处理

零历史用户没有可供 I2I 使用的种子电影。先利用主动选择的偏好，或给出热门列表。出现少量历史后就可以逐步引入探索。

**冷启动检测** 很简单——历史交互少于阈值即冷启动用户：

```python
from typing import Any, Dict

class ColdStartDetector:
    def __init__(self, threshold: int = 5):
        self.threshold = threshold
    def is_cold_start(self, user_features: Dict[str, Any]) -> bool:
        hist_movie_ids = user_features.get("hist_movie_ids", [])
        if not hist_movie_ids:
            return True
        return len(hist_movie_ids) < self.threshold             # ← KEY LINE: 交互次数 < 阈值 → 冷启动
```

阈值需权衡：太低用户偏好未稳就进正常流；太高用户久等不到个性化。默认 **5 次**。

**三种策略** 由 `ColdStartService` 统一管理：

```python
class ColdStartService:
    def __init__(self):
        self.detector = ColdStartDetector(threshold=5)
        self.strategies = [
            UCBGenreStrategy(),        # 优先级 1：UCB 探索
            PreferredGenreStrategy(),  # 优先级 2：用户偏好
            PopularRecentStrategy(),   # 优先级 3：热门兜底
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

例如要给出 20 部，已有结算记录时可分 14 个位置给 UCB，只有偏好设置时可分 16 个位置给偏好策略。其余名额和短缺的部分由热门补齐，最后去重。两种信息都没有就从热门开始。

![冷启动三级策略：UCB 探索 / 偏好类型 / 热门兜底，按信息量动态分配配额](../images/part11-coldstart.svg)

**UCB 究竟数什么？** 假设推荐了十次，只有一次收到评分。若把“评分次数”当作“推荐次数”，会把这个类型当成只试过一次。先约定一次试验的边界。

本实验只统计从线上开始记录的展示。每次实际展示归到一个选中的主类型。24 小时后结算一次，奖励为这个窗口内最后一次评分除以 10，未评分记 0。这个目标同时受评分意愿和满意度影响。未评分得到 0 奖励，不能推断用户讨厌该片。没有展示日志的 MovieLens 不能直接还原这些计数。

对该用户，$n_g$ 为类型 $g$ 已结算的展示数，$N=\sum_g n_g$。先选择未试过的可用类型。对 $n_g>0$ 的类型，用平均奖励加探索项，$c$ 为非负系数。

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

十次展示已经结算，一次打 10 分，其余无反馈。平均奖励为 1 ÷ 10 = 0.1。若十次都无反馈，均值为 0，次数仍为 10。未试类型有明确优先级，已试类型的分数即使超过 3 也不会挤掉它。

服务中按展示 ID 去重，原子地更新每位用户的 `genre_ucb` 计数和奖励和。另记尚未结算的展示，控制重复探索。演示按给定顺序打破平局。偏好策略可在 Elasticsearch 中要求十分制均分至少 6、评分数至少 20。

---

## 11.4.2 多路召回

有足够历史行为的用户进入正常流程。第一阶段召回，从全库快速筛候选。

**用户向量召回。** 用户 7 的电影历史按从早到晚写入 `[10,20,30]`。取最近十条，仍按这个方向编码。用户塔看到的最后一格是 30。在线用离线原词表，不重新排序已有编码。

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

**相似电影召回。** 历史来自 Redis 的 `LRANGE` 时，先把字符串转成整数。本例把最新记录存在最右侧，所以用 `history[-1]` 取种子。电影 20 的词表编码是 2，但在 `[10,20]` 中的行号是 1。未知电影直接返回空路，由其他路径补候选。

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

若检索向量全为 0，`unit_rows` 会拒绝计算。服务记录这一路失败，其余路径继续。预计算的矩阵在加载时已经检查过。两路都跳过用户评过的电影。

**偏好类型召回。** 在用户常评的三个类型里找热门电影。它能补充向量模型未覆盖的新片。

**Snake Merge。** 把每路的 ID 包装为含 `movie_id` 和来源的记录。按照 A、B、C、C、B、A 的顺序往返，每次最多读一条。第一条入选记录保留来源，后来的重复 ID 跳过。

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

试着合并 `A=[1,2]`、`B=[1,3]`、`C=[4,5]`，只取三部。A 先取 1，B 的 1 重复，C 取 4，折返时 C 再取 5。结果 `[1,4,5]` 没有 B 的独有电影。轮流读取能降低一路占满的风险。若要求每路至少一部，应另设去重后的配额。候选为空、来源重叠或名额少于路径数时，要说明配额不可满足。

![多路召回：三策略并行 + Snake Merge 蛇形融合去重](../images/part11-multirecall.svg)

---

## 11.4.3 精准排序（DeepFM）

召回给出的是合并后的顺序。用与训练相同的两个字段逐对打分。对用户 7 的三个候选，用户编码重复三次，电影编码各取一次。模型从评分和采样数据学习相对偏好，缺少真实曝光日志与校准，不能把 0.8 解读为 80% 的点击概率。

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

一次推理处理整个批次。在异步接口中可以通过 `await asyncio.to_thread(rank, bundle, user, candidates, k)` 调用同步函数。并发上限按推理框架和内存预算设置。若推理失败，可以保留蛇形合并的顺序并标明降级，不直接比较各路量纲不同的召回分。

---

## 11.4.4 多样性重排

连续最多两部动作片。已有 `[喜剧, 动作]` 时可以再放一部动作片，此时末尾恰好两部。只有最后两部都是动作片时才要拒绝下一部。把上限改成 1，只需检查最后一部。

先为每个候选补上主类型 `genre` 与年代 `decade`。下例每次同时检查两列，避免年代调整又破坏类型约束。缺失值统一作为同一个类别处理。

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

**为什么可以少返回？** 对 `[A,A,A]`，上限 2 时任何排列都要少一项。不能把剩下的一项直接补到最后。至多 8 项时按原排名顺序回溯，优先完整解，否则取最先找到的最长合法列表。最坏情况下搜索接近阶乘级。更长列表只贪心选取第一个合适的候选，可能错过可行的完整排列。这里把约束放在数量之前，记录少返回的数目。

![候选 A、B、C 都是喜剧，D 是剧情片。第三个位置改选 D，让 C 排在它后面。](../images/part11-ranking-rerank.svg)

---

## 11.4.5 API 集成与服务启动

### 先把磁盘上的包变成可用的对象

接上 [11.3](./offline-pipeline.md)。准备候选版本时，先检查清单、词表、矩阵和 ID。最后加载两个模型，做一次小预测，验证输入字段和输出维度。所有步骤都成功，才把新对象交给请求。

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

一个服务进程创建一个管理器。在启动时和定时任务里调用 `refresh()`。重载任务互斥，读者只在取引用时短暂加锁。已拿到 v1 的请求即使遇到切换也一路用 v1。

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

刷新失败时保留已验证的旧对象，首次失败则保持未就绪。记录失败并重试，监控实际版本和目标版本。这里假定文件来自可信发布者，资源在发布后只读，更新按版本号区分。多个进程会各自刷新，允许短暂版本差异。

### 试一试，拿走 v2 的矩阵

下面用两个小函数模拟训练后的模型，读写真实的临时文件。`.keras` 文件里只放版本字符串，对应的 `fake_load` 只用于实验。接入真实模型时换成相应的 Keras 加载函数。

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

v2 调换了两行，电影 ID 和对应向量一起移动。电影 20 的行号变化，检索结果应该相同。依次打印 `v1 1 [10]`、`v2 0 [10]`、`v1 1 [10]`。再试一次，第二轮切换前在临时目录里把 v2 的矩阵移到别处。此时 `refresh()` 返回 `False`，演示会抛出异常。在抛出前检查 `service.snapshot().version`，它仍应是 `v1`。

### 把同一份请求交给前后端

下面是 [FastAPI 请求体](https://fastapi.tiangolo.com/tutorial/body/)示例，使用 Pydantic 2。应用负责提供 `router`、鉴权、电影详情查询、流程和资源管理器。路由前缀为 `/api/recommendations`，客户端调用 `POST /api/recommendations/recommend`。请求体只接收数量，身份由鉴权依赖给出。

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

请求样例

```json
{"top_k": 1, "recall_top_k": 100}
```

响应样例。`item_features_provider` 返回按整数 ID 索引的电影公开字段。候选为空时，`recommendations` 是空数组。

```json
{
  "recommendations": [
    {"movie_id": 10, "title": "Orbit", "score": 0.8, "recall_type": "i2i"}
  ],
  "is_cold_start": false,
  "ranking_strategy": "DeepFM"
}
```

调试时逐一排除。没有有效身份时，鉴权依赖返回 401。数量越界或附带 `user_id` 时返回 422。首次模型包尚未就绪时返回 503。服务进程存活与模型可用应分开检查。

---

## 11.4 容易出错的地方

| 序号 | 误区 | 例子 | 原因 | 改法 |
|---|---------|---------|---------------|-----|
| 1 | 线上重新拟合词表 | 电影编码错位 | 同一数字代表另一部电影 | 复用对应版本词表 |
| 2 | 冷启动阈值乱设 | 阈值=50 | 用户久等不到个性化 | 默认 5，按业务调 |
| 3 | 单路召回不融合 | 只用向量召回 | 覆盖/多样性不足 | 多路 + Snake Merge |
| 4 | 直接比较不同来源的分数 | 热度和余弦混排 | 量纲不同 | 降级时保留合并顺序 |
| 5 | 把剩余电影补到末尾 | 产生三连 | 跳过最后的约束检查 | 接受短列表并记录差额 |
| 6 | 加载一半即切换 | 新旧向量混用 | 内存资源未对齐 | 验证整包后替换 |

---

## 本章小结

### 概念速查

| 概念 | 要点 | 用途 |
|---------|-----------|----------------|
| 管线 | 一个请求只取一次模型包 | 避免混版 |
| UCB | 结算后的展示与奖励 | 区分未试和试过但没有评分 |
| 多路召回 | 蛇形合并与去重 | 让每路都有被读取的机会 |
| 排序 | DeepFM 批量打偏好分 | 失败时保留合并顺序 |
| 重排 | 同时检查类型和年代 | 限制连续重复 |
| 资源管理器 | 检查版本并验证新包 | 保留可用的旧版 |

### 常见问题

**Q1: 冷启动阈值 5 是怎么定的？**
> 答　经验值。太低用户偏好未稳就进正常流（召回/排序仍弱），太高用户久等不到个性化。按业务交互密度调，高频场景可降、低频可升。

**Q2: Snake Merge 和直接拼接去重有何不同？**
> 拼接会先读完一路。蛇形合并轮流读取，但某路可能只有重复电影，或在轮到它之前名额就满了。

**Q3: 排序模型挂了为什么不直接报错？**
> 已有可用候选时，可以保留合并顺序并标注降级。若连初始资源都没有，则明确返回 503。

### 前后关联

- **11.3** 提供物品向量、编码器、模型，是在线所有召回/排序的输入。
- **2.3（双塔）** 与 **3.2（DeepFM）** 是召回、排序模型的算法依据。
- **4.2（多样性重排）** 解释打散策略的理论动机；本项目是其实例。
- **11.5** 的推荐 API 即调用本节 `pipeline.recommend`。
- **11.6** 讨论如何让这整套在线服务容器化稳定运行。

---

## 动手练习

**练习 11.4.1 — 冷启动判定** 基础

某用户历史观影 `[101, 202, 303]`（3 部），`cold_start_threshold=5`。`is_cold_start` 返回什么？若他又评了 3 部（共 6 部）呢？

<details>
<summary>查看解答</summary>

**答：** 3 < 5 → 返回 True（冷启动）。共 6 部时 6 >= 5 → 返回 False（走正常流程）。

**要点**
- 阈值比较是「少于阈值即冷启动」。
- 随行为积累自然过渡到正常流。

</details>

---

**练习 11.4.2 — UCB 探索项** 基础

类型 A 有 100 次已结算展示，B 有 2 次。若 $c>0$，谁的探索项更大？

<details>
<summary>查看解答</summary>

**答**　B。共同因子为 $c\sqrt{\ln(N+1)}$，B 的探索项是 A 的 $\sqrt{100/2}=\sqrt{50}$ 倍。次数为 0 时先试用，不套用除法公式。

</details>

---

**练习 11.4.3 — Snake Merge 顺序** 进阶

三路召回 A、B、C 各返回候选 [a1,a2]、[b1,b2]、[c1,c2]，top_k=4，且所有 movie_id 不重复。Snake Merge 合并的前 4 个（去重后）依次是什么？

<details>
<summary>查看解答</summary>

**答：** 顺序 A→B→C→C→B→A…。取 a1,b1,c1，再返回 C 取 c2。前 4 个 = [a1, b1, c1, c2]。

**要点**
- 蛇形在端点折返，重复 ID 也消耗一次读取机会。
- 去重避免跨路重复进排序。

</details>

---

**练习 11.4.4 — 编码一致性** 进阶

用户词表为 `{"7": 1, "9": 2}`。输入整数 9、字符串 `"9"` 和未见过的 12，`encode` 分别返回什么？

<details>
<summary>查看解答</summary>

**答**　依次为 2、2、0。先统一成字符串键，再读取保存的编码。若整个用户词表丢失，应拒绝加载该版本。

</details>

---

**挑战题 · 设计降级链** 挑战

旧包可用，新包加载失败。若旧包随后又遇到一次排序推理异常，请分两步说明如何处理。

<details>
<summary>提示</summary>

加载失败时保留旧包，记录版本与错误。若一次排序推理失败，保留已去重的召回顺序，截取所需数量，重排后返回并标明降级。对比正常请求与降级请求的表现，再决定是否启用备用排序模型。

</details>

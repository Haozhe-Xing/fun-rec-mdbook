<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">约 30 分钟</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">进阶</span>
</div>

# 离线流水线

> 请先读完 [11.2](./project-architecture.md) 的离线数据流与组件边界。本节把这五个环节落成代码：特征工程 → 模型训练 → 向量生成 → 特征上线 → 模型部署。

一条 12:30 的评分，能不能用 13:00 才出现的电影来构造负样本？带着这个问题，跟踪这条记录怎样变成训练样本、向量和可供线上加载的一组文件。

读完本章，你将能够：

- 描述离线目录结构与 `pipeline.py` 的模块化编排方式
- 用 **滑动窗口** 构建 YouTubeDNN 时序样本，并理解左填充与编码从 1 起始的细节
- 用预测前的记录构造偏好标签，区分低分和没有评分
- 写出 YouTubeDNN 训练后 **物品向量预计算 + 归一化** 的代码，并解释其意义
- 描述 Redis 特征写入（Hash/List + Pipeline）与模型部署（版本指针）的实现
- 完成 5 道分层练习题，巩固工程要点

---

## 11.3.0 代码结构

下面用 `web_project/backend/offline/` 的职责划分说明工程结构。带省略号的配置和训练代码是节选。标有 `# lab` 的 Python 片段组成一个能单独测试的小实验，按本节和 [11.4](./online-pipeline.md) 的顺序放进同一个文件即可。实验用 Python 3.10+ 和 NumPy，不需要电影数据、数据库或训练框架。

```
offline/
├── pipeline.py                     # 流水线入口
├── config.py                       # 配置管理
├── feature/                        # 特征工程
│   ├── preprocess_retrieval.py     # 召回模型特征处理
│   └── preprocess_ranking.py       # 排序模型特征处理
├── training/                       # 模型训练
│   ├── train_retrieval.py          # 召回模型训练
│   └── train_ranking.py            # 排序模型训练
└── storage/                        # 存储部署
    ├── redis_ingest.py             # 特征上线
    └── local_deploy.py             # 模型部署
```

![离线流水线：特征工程→训练→向量生成→上线→部署，模块化按需运行](../images/part11-offline-pipeline.svg)

整个流程由 `pipeline.py` 统一编排，支持按需运行指定步骤：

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

这种模块化设计便于调试：可只重训排序模型而不动召回。配置集中在 `config.py`，用环境变量切换数据路径与服务地址：

```python
import os
from pathlib import Path

class Config:
    # 数据路径
    TEMP_DIR = Path(os.environ["FUNREC_PROCESSED_DATA_PATH"]) / "web_project"
    DATASET_DIR = Path(os.environ["FUNREC_RAW_DATA_PATH"])

    # 特征工程参数
    MAX_SEQ_LEN = 10      # 历史序列最大长度
    EMB_DIM = 16          # Embedding 维度
    NEG_SAMPLE_SIZE = 20  # 负采样数量

    # 训练参数
    BATCH_SIZE = 128
    EPOCHS = 3
    LEARNING_RATE = 0.001

    # 存储服务配置
    DEPLOY_DIR = TEMP_DIR / "deployed_models"  # 模型部署目录
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
```

---

## 11.3.1 特征工程

一部电影可以同时出现在两种任务里。召回要预测下一条评分涉及哪部电影，排序要比较用户可能更喜欢哪一部。两者都要先确定预测时刻。

### 原始数据加载

[MovieLens 1M 原始数据说明](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)列出了用户、电影、评分和时间戳。原始评分用整数 1–5 星。下面的三个 `.pkl` 文件来自项目预处理，只读取来源可信的本地文件。原始数据没有逐次展示记录，不能从“没有评分”推断“看过但没点”。

```python
import pandas as pd

def load_raw_data():
    df_movies = pd.read_pickle(config.DATASET_DIR / "movies.pkl")
    df_ratings = pd.read_pickle(config.DATASET_DIR / "ratings.pkl")
    df_users = pd.read_pickle(config.DATASET_DIR / "users.pkl")
    return df_movies, df_ratings, df_users
```

### 召回模型的特征处理

**先画出时间边界。** 沿用第 7 章的 12:30 作为预测时刻。训练集与测试集的分界设在这之后。小林在此前给电影 10、20、30 各打了 3 星。12:30 给电影 40 打 2 星，13:00 小林给电影 50 打了 5 星，这是电影 50 的首条记录。只有评分日志时，用“首次有记录”保守地近似入库时刻。

先遮住 12:30 及之后的记录，写出小林的历史、个人均值和负样本池。这里假设更早还有另一位用户给电影 60 打过分，其余电影都没有记录。

![12:30 之前可见 10、20、30 和 60。个人均值为 3，未评池只有 60。13:00 出现的 50 不能倒流到训练样本。](../images/part11-time-boundary.svg)

**算一条，再算一批。** 历史是 `[10, 20, 30]`，均值为 3，可抽取的未评电影只有 60。先算完同一时刻的所有样本，再把这一批评分写入历史。没有历史时先用固定的 3 星作基准。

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

本例输入是无缺失的整数时间戳和整数 ID 组成的记录列表。相同时间的记录在进入历史时按用户和电影 ID 排序，便于复现，没有推断同一秒内的先后。全局分界 `cutoff` 之前训练，从分界时刻起测试，不能因缺列改成随机划分。测试采用滚动回放，模型和词表冻结，已发生的测试事件可以进入下一时刻的历史。若模拟整批一次预测，应冻结分界处的历史。

代码为便于手算，每条记录重建一次候选池。大数据上应维护按时间可用的目录和用户已评集合。电影热度、平均分也只能取到预测前。首次出现的电影可以是本条标签，但不在当时的可召回库中，做召回评估时要单列这类冷物品的数量和覆盖率。

**编码是查表，矩阵行号是位置。** 词表只用训练期的 ID 拟合。电影 10、20 可以分别使用编码 1、2，而向量文件的行号是 0、1。空值和未见类别编码为 0。缺一张表则说明模型包不完整，应该报错。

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

用原始 ID 的十进制字符串作键，这样 JSON 写入和读回都能查到同一项。训练输入要先编码再填充。召回只用有历史的行作“下一部被评分的电影”样本，排序可以使用首条评分。对 `[10,20,30]` 左补至五项，若编码为 1、2、3，结果是 `[0,0,1,2,3]`。做均值池化时排除 0，全部为空则走冷启动。

![特征工程：类别编码从 1 起、滑动窗口构样本、左填充定长](../images/part11-feature-engineering.svg)

### 排序模型的特征处理

**2 星算正例吗？** 在这条教学规则里，评分至少达到“历史均值减 1 星”就记为 `liked = 1`。小林的门槛是 2 星，恰好达到。把 13:00 的评分从 5 换成 1，12:30 的门槛始终是 2。若误用全量均值，门槛会从 2.2 变为 1.4，过去的标签竟随未来改变。

这种宽松的规则衡量相对偏好，可能把不喜欢的电影也算为正例。比较其他阈值时，先明确要预测的行为。

| 训练记录 | 怎么用 | 能说明什么 |
|---|---|---|
| 低于门槛的真实评分 | 该行标 0，单独保留 | 有评分证据的代理负例 |
| 当时可见但没评过的电影 | 每个正例最多另抽 3 部，训练标签 0 | 弱证据，用户可能根本没见过 |
| 展示后在观察窗内没点 | 本数据没有该记录 | 有展示和点击日志才能建立这类标签 |

例如全五星用户没有低分负例，若可抽取集合为 `{60,70}` 就抽两部。首次评分为 1 星时，先验为 3，标签为 0，不再抽样。小林在 12:30 只能抽 60，不能重复三次。若要找难分的负例，可以用当时已有模型挑高分未评电影，但仍有误标风险。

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

这里的 1∶3 是正例与**额外采样数的上限**。低分记录另计。评估集保留实际评分，不把采样负例混入真实标签。召回训练另有自己的类别采样器。

---

## 11.3.2 召回模型训练（YouTubeDNN）

[2.3 双塔模型](../part2-retrieval/two-tower.md)里，用户塔和物品塔各自输出一个向量。本例用它们的内积比较电影。

**模型配置** 要点：

```python
model_config_dict = {
    "features": {
        "emb_dim": 16, "max_seq_len": 10, "task_names": ["movie_id"],
        "features": [
            {"name": "user_id", "group": ["user_dnn"], "vocab_size": ...},
            {"name": "movie_id", "group": ["target_item"], "vocab_size": ...},
            {"name": "hist_movie_id", "emb_name": "movie_id",           # ← KEY LINE: 历史与目标共享 Embedding
             "group": ["raw_hist_seq"], "combiner": "mean", "vocab_size": ...},
        ]
    },
    "training": {
        "build_function": "funrec.models.youtubednn.build_youtubednn_model",
        "model_params": {"emb_dim": 16, "neg_sample": 20, "dnn_units": [64, 32]},
        "loss": "sampledsoftmaxloss", "batch_size": 128, "epochs": 3,  # ← KEY LINE: Sampled Softmax 应对大词表
    },
}
```

历史和目标共用电影词表。平均池化时只除以有效项数，避免两个填充位稀释三个真实向量。召回损失从训练类别中抽取对照类，此处配置为 20，和排序的采样比例相互独立。时间回放时，若要模拟每个历史时刻的目录，应把类别采样器也限制在该时刻可见的电影。

**训练流程** 封装在 `run_retrieval_training`：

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

YouTubeDNN 返回三模型：完整、用户塔、物品塔。在线只需用户塔（实时算用户向量）+ 预计算物品向量（物品塔生成）。

**导出物品向量。** 这里采用 [Keras 3 的原生保存格式](https://keras.io/guides/migrating_to_keras_3/)。用户塔与排序模型交给线上服务，物品塔留在离线环境生成矩阵。训练和加载要使用兼容的依赖与已注册的自定义层。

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

保存 `ids` 和 `vectors` 时要保持同一行序。仅归一化电影向量时，分数仍受用户向量长度影响。两侧都归一化后，内积才等于余弦相似度。

![YouTubeDNN 训练：用户塔/物品塔 + Sampled Softmax，离线预计算物品向量并归一化](../images/part11-training-recall.svg)

---

## 11.3.3 排序模型训练（DeepFM）

[3.2 特征交叉](../part3-ranking/feature-crossing.md)中的 DeepFM 把一阶项及 FM 二阶交互与 DNN 的输出相加，再用 Sigmoid 给出相对偏好分。

**模型配置** 不需要区分塔，所有特征同输入：

```python
model_config_dict = {
    "features": {
"emb_dim": 16, "task_names": ["liked"],
        "features": [
            {"name": "user_id", "group": ["deepfm", "linear"], "vocab_size": ...},  # ← KEY LINE: 同特征进两组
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

`group` 字段指定特征归属：`deepfm` 参与 FM 二阶交叉，`linear` 参与一阶线性。两者都放，模型同时学一阶效应与二阶交互。

排序实验只用用户和电影 ID。若加入类型等特征，也要保存对应词表与特征顺序。选超参数时从训练期末尾留出一整段验证期，验证前重新拟合词表，测试集只用于最后评估。

```python
def run_ranking_training():
    models = train_model(cfg.training, feature_columns, processed_data)
    main_model = models[0]
    main_model.save(config.SAVED_MODELS_DIR / "ranker.keras")
```

**AUC 怎么读？** 随机选一条正例和一条负例，正例分数更高记 1，平分记 0.5。平均分就是经验 AUC。只有一个类别时无法计算。改变负例来源会改变这场比较的难度，所以要一起报告验证期和标签规则。

![DeepFM 共用输入，FM 和 DNN 并行打分，再求和并应用 Sigmoid。](../images/part11-training-ranking.svg)

---

## 11.3.4 特征上线与模型部署

训练完需把产出部署到在线可访问的存储：Redis 存用户特征，共享目录存模型文件。

### Redis 特征写入

这里假设电影表的 `genres` 列是用 `|` 分隔的字符串，每个评分对应的电影都在表中。按评分次数统计常见类型，高频只说明接触多，未必喜欢。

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
        pipeline.hset(key, mapping=profile_data)                     # ← KEY LINE: 用户画像存 Hash
        if n % 1000 == 0:
            pipeline.execute()                                       # ← KEY LINE: 批量执行，减少网络往返
    pipeline.execute()

    # 行为历史（List）+ 偏好类目（Top3，写回 profile）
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
            pipeline.rpush(history_key, *chunk)                      # ← KEY LINE: 行为序列存 List，保时序
        all_genres = (g for mid in movie_ids for g in genres[mid].split("|") if g)
        top_3 = [g for g, c in Counter(all_genres).most_common(3)]
        pipeline.hset(f"user:{user_id}:profile", "frequent_genres", ",".join(top_3))
    pipeline.execute()
```

用 Hash 存画像，用 List 存历史，批量提交以减少往返。这里只展示首次离线导入。在线服务运行期间重建列表会覆盖刚写入的记录，需要另建快照并补齐增量。`RPUSH` 把最新行为放在最右端。

### 一起发布，一起回滚

假设 v1 把电影 20 放在第 1 行，v2 把它放在第 0 行。如果行号映射已换成 v2，矩阵却仍是 v1，同一个行号会取到另一部电影。把下面五个文件放在同一个版本目录，随附清单记录版本、维度和每份文件的校验值。

```text
deployed_models/
  active.json                 {"version": "v1"}
  v1/
    manifest.json
    user.keras       ranker.keras
    movie_ids.npy    item_embeddings.npy
    vocab.json
```

**先写文件，再切指针。** 这里约定只有一个发布者，版本名用 `v1`、`v2` 等正整数编号。所有文件来自同一次可信的导出，版本目录建好后不覆盖。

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

![v2 资源齐全且校验通过才切换。若缺矩阵，仍由 v1 处理请求。](../images/part11-deploy.svg)

`publish` 完成后，先用 [11.4](./online-pipeline.md) 的 `read_release` 试加载，再调用 `activate`。同一文件系统内替换指针，让读取者看到完整的新文件或旧文件。服务进程还要主动读指针并验证新包。文件校验能发现写入清单之后的损坏，不能证明训练阶段就没有错配。上线前还要用已知样本核对预测。

---

## 11.3 容易出错的地方

| 序号 | 误区 | 例子 | 原因 | 改法 |
|---|---------|---------|---------------|-----|
| 1 | 先算全量均值 | 13:00 的评分改变 12:30 的标签 | 特征越过预测时间 | 同时刻先预测后更新 |
| 2 | 把编码当成行号 | 用编码 2 访问两行矩阵 | 行号从 0 起 | 按原始电影 ID 查行号 |
| 3 | 只归一化电影向量 | 长度为 3 的用户向量得 3 分 | 内积仍受长度影响 | 两侧都归一化 |
| 4 | 把未评分当作没点击 | 给没见过的电影标 0 | 缺少展示证据 | 区分采样和观测 |
| 5 | 只替换模型 | 新词表配旧矩阵 | 版本错位 | 整包校验通过再切换 |
| 6 | 逐条写 Redis | 循环 hset 不批量 | 网络往返爆炸，写入极慢 | 用 pipeline 批量执行 |

---

## 本章小结

### 概念速查

| 概念 | 要点 | 用途 |
|---------|-----------|----------------|
| 模块化流水线 | pipeline.py 按步编排、可单跑 | 便于调试与增量更新 |
| 滑动窗口样本 | 前 k 预测 k+1，左填充定长 | 模拟真实「预测下一部」 |
| 时序划分 | 训练早于全局分界，逐事件回放 | 限制每次预测能看到的记录 |
| 物品向量预计算 | 一次导出向量和原始 ID | 减少重复推理 |
| 负样本 | 每个正例最多另抽 3 个 | 未评价和低评价分别记录 |
| Redis 与版本目录 | 画像和历史可更新，模型包按版本保存 | 新包损坏时继续使用旧包 |

### 常见问题

**Q1: 为什么召回要单独存用户塔和物品塔？**
> 答　在线只需用户塔（实时算用户向量）和预计算物品向量（离线批量生成）。物品塔本身不在线用，但用于离线产出向量，故都存档以备重训。

**Q2: 为什么标签用「相对个人均值-1」而不是绝对阈值？**
> 有人常打 5 星，有人常打 3 星。个人历史均值能反映这种差异，但减去 1 星是人为选择。要在验证期比较不同阈值。

**Q3: 版本指针 active.json 解决了什么？**
> 它标出希望加载的版本。服务发现变化后还要验证新包并切换内存对象，回滚也要走同样的步骤。

### 前后关联

- **2.3（双塔）** 解释 YouTubeDNN 结构与 Sampled Softmax 原理。
- **3.2（DeepFM）** 解释 FM+DNN 结构与 AUC 评估。
- **11.2** 给出离线数据流与组件边界。
- **11.4** 消费本节产出的物品向量、编码器与模型。
- [11.6](./deployment.md) 给出如何在完整工程里核对部署路径。

---

## 动手练习

**练习 11.3.1 — 时序划分的意义** 基础

先按时间切分，再把全表均值拼回训练集，能阻止数据泄漏吗？用小林 12:30 的评分说明。

<details>
<summary>查看解答</summary>

**答**　不能。全量均值把未来的 5 星也算了进去，门槛从 2 变成 2.2，2 星被改判为负例。分界限制了哪些行参与训练，还要限制构造每一行时能看到什么。离线指标可能因此虚高，变化方向没有保证。

</details>

---

**练习 11.3.2 — 左填充的作用** 基础

为何采用左填充而非右填充？若某用户历史为 [A,B,C]（时间序），`MAX_SEQ_LEN=5`，左填充后序列是什么？

<details>
<summary>查看解答</summary>

**答**　`[0,0,A,B,C]`。最后一格总是最近的一部。均值池化时要遮住两个 0 并除以 3。左填充本身不会为最近的电影增加权重。

</details>

---

**练习 11.3.3 — 物品向量归一化** 进阶

若只有物品向量 $v$ 归一化，用户向量 $u$ 的长度为 3，内积能等于 3 吗？两侧都归一化呢？

<details>
<summary>查看解答</summary>

**答**　同方向时能达到 3。由 $u^\top v=\|u\|\|v\|\cos\theta$，第一种情况范围是 $[-3,3]$，第二种是 $[-1,1]$。零向量没有方向，应在归一化前处理。

</details>

---

**练习 11.3.4 — 负样本比例** 进阶

排序训练的额外采样上限从 3 增到 10 会怎样？若连低分样本也删掉，只用正例训练二元交叉熵，又会怎样？

<details>
<summary>查看解答</summary>

**答**　额外样本增加计算量，还会改变训练中的正例比例。新增样本是否有用要在同一验证集上比较。全正例时单条损失为 $-\log p$，模型把所有分数推向 1 就能降低损失。召回阶段的 Sampled Softmax 有自己的采样器，不受这项排序设置直接控制。

</details>

---

**挑战题 · 设计一次热更新** 挑战

假设线上 DeepFM 模型要升级到 v2，且不能停服、要能回滚。请基于 active.json 机制，描述离线侧与在线侧各自需要做什么（150 字内）。

<details>
<summary>提示</summary>

离线把新排序模型和对应资源放进 v2，试加载后切换指针。线上每个进程检查新版本，完整校验后替换引用，旧请求继续用 v1。若失败，保留 v1 并报警。回滚时把指针改回 v1，确认各进程实际版本。

</details>

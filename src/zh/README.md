# 推荐系统

片库里有几千部电影，首页该先放哪几部？学完这本书，你能用观众的评分做一个**电影推荐系统**，给不同的人排出不同的片单。你还可以给片单加条规则，比如动作片最多连续放两部。

先给书架挑两篇文章。**请选两次，每次都让总分尽量高。** 第一次任选两篇，第二次要求两篇讲不同的主题。

- A 和 B 都讲树的遍历，分别得了 92 分和 90 分。
- C 讲图搜索，得了 84 分。D 讲栈，得了 73 分。

**[到第 1.1 节核对你选的两组文章](part1-introduction/recommender-system-basics.md)**

![排序时 A 和 B 得分最高。要求覆盖两个主题后，保留 A，把 B 换成 C。](images/book-shelf-selection.svg)

第一次选 A 和 B，共 182 分。第二次选 A 和 C，共 176 分。B 的分数没变，为什么会落选？如果你能用“两篇都讲树的遍历”解释这次换位，就理解了图中最后一步的**重排**。

## 内容地图

前四篇跟着一次推荐请求，看系统怎样挑出候选文章、打分、安排展示顺序。想搭一个能运行的服务，可以从第 11 篇的电影推荐项目开始。

| 篇章 | 主题 | 你将学到什么 |
| --- | --- | --- |
| [第 1 篇](part1-introduction/README.md) | 推荐系统全景 | 推荐系统基本问题、技术地图、特征与 Embedding 基础 |
| [第 2 篇](part2-retrieval/README.md) | 快速候选召回 | 协同过滤、向量召回、双塔、序列召回、流式索引 |
| [第 3 篇](part3-ranking/README.md) | 精准偏好预测 | Wide&Deep、特征交叉、序列建模、多目标、多场景 |
| [第 4 篇](part4-rerank/README.md) | 重排多样性建模 | MMR、DPP、个性化重排与列表级优化 |
| [第 5 篇](part5-trends/README.md) | 前沿趋势 | 去偏、冷启动、生成式推荐范式演进 |
| [第 6 篇](part6-gr-basic/README.md) | 生成式推荐基础 | 生成式范式、LLM 基础、Codebook、语义 ID |
| [第 7 篇](part7-scaling/README.md) | Scaling 生成式排序 | HSTU、生成式排序、MTGR、RankMixer、OneTrans |
| [第 8 篇](part8-e2e/README.md) | 端到端生成式应用 | 推荐、搜索、广告中的端到端生成式建模 |
| [第 9 篇](part9-thinking/README.md) | 推荐中的思考与推理 | 语义对齐、推理框架、自主推理探索 |
| [第 10 篇](part10-diffusion/README.md) | 扩散模型推荐 | 扩散基础、数据增强、推荐应用 |
| [第 11 篇](part11-project/README.md) | 电影推荐系统实战 | 系统架构、离线管线、在线管线、前端与部署 |
| [第 12 篇](part12-computational-advertising/README.md) | 计算广告专题 | 拍卖机制、智能出价、合约与竞价广告、定向、数据交易、实验与反作弊 |

想自己算一次相似度，可以用[图书馆的收藏记录](part2-retrieval/collaborative-filtering.md)。想看看多选一篇会怎样影响其他文章的得分，试试[从五篇里选三篇](part4-rerank/greedy-rerank.md)。

两位读者收藏了相同的文章，顺序正好相反。只看共同收藏能区分他们吗？先看[哪些文章算邻居](part2-retrieval/vector-recall-i2i.md)，再看[怎样用上阅读顺序](part2-retrieval/sequence-recall.md)。

后半本从[大模型怎样学习推荐](part6-gr-basic/llm-foundation.md)讲到计算广告。遇到陌生的缩写，可以查[术语表](GLOSSARY.md)。

本书在 Datawhale 开源项目 [fun-rec](https://github.com/datawhalechina/fun-rec) 的基础上重写和扩展。

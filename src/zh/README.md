# 推荐系统

你刚收藏了一篇二叉树教程。下次打开书架，第一排会出现什么？只给它两个位置。你会放两篇讲树的文章，还是给图搜索留一格？

![同一批文章经过召回、排序和重排，最后留下 A 和 C。](images/book-shelf-selection.svg)

- 想知道一篇文章怎么从几千篇里选出来，读[一次推荐的三个步骤](part1-introduction/recommender-system-basics.md)。
- 想自己算一遍，拿纸笔跟着[三本书和八位读者](part2-retrieval/collaborative-filtering.md)走一遍。
- 想知道列表里为什么没有分数第二高的文章，看看[重排时改变的分数](part4-rerank/greedy-rerank.md)。
- 想了解怎么用阅读顺序训练模型，先看[哪些物品算邻居](part2-retrieval/vector-recall-i2i.md)，再读[大模型怎样学习推荐](part6-gr-basic/llm-foundation.md)。

本书在 Datawhale 开源项目 [fun-rec](https://github.com/datawhalechina/fun-rec) 的基础上重写和扩展。后半部分还可以按主题查阅生成式推荐和计算广告。

## 内容地图

第一次读，可以先跟一条请求走完前四篇，看看文章是怎么被选出来的。想动手搭服务，可以直接翻到第 11 篇，从线上请求往回找它用到的离线数据。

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
| [第 11 篇](part11-project/README.md) | 生成式推荐系统实战 | 系统架构、离线管线、在线管线、前端与部署 |
| [第 12 篇](part12-computational-advertising/README.md) | 计算广告专题 | 拍卖机制、智能出价、合约与竞价广告、定向、数据交易、实验与反作弊 |

**试一试。** 两位读者收藏了相同的文章，但阅读顺序正好相反。只看共同收藏的算法能区分他们吗？想好答案，再去看[序列召回](part2-retrieval/sequence-recall.md)。

遇到陌生的缩写，可以查[术语表](GLOSSARY.md)。

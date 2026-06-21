# zkbio-rag-demo

一个 RAG 学习项目:把 PubMed 论文向量检索和 KEGG 代谢通路图谱结合起来,
让回答同时带文献引用和通路引用 —— 探索 GraphRAG 在结构化 + 非结构化数据融合场景下的可行性。

## 为什么是这个数据组合

近一年在系统学习 LangChain / RAG / GraphRAG。挑场景练手时,想找一个**有结构化数据 +
非结构化数据天然共存**的领域,公开 API 友好。最后落到:

- **PubMed E-utilities** — 论文摘要,非结构化文本,免费 API
- **KEGG REST API** — 代谢通路图谱,天然图结构,免费 API

这两个数据源融合做 RAG,刚好可以验证:
- 纯文本 RAG 在结构化数据(图)上的局限
- GraphRAG 在多源融合时的实际收益
- 国产 LLM + 离线 embedding 的本地化可行性

数据集很小(10 篇论文 + 3 个 E. coli 通路),目标是验证 pipeline 正确性,
不是检验真实检索质量。

## 跑起来

```bash
# 装环境
uv sync

# 配置 key
cp .env.example .env
# 在 .env 里填 ZHIPUAI_API_KEY,智谱开放平台免费申请

# 准备数据 (~1 分钟)
uv run fetch_pubmed.py
uv run kegg_graph.py

# 跑几个模块看效果
uv run rag_hello.py     # baseline: 纯论文 RAG
uv run graphrag.py      # 论文 + KEGG 双源检索
```

## 技术栈

- LLM: GLM-4-Flash(国产,智谱开放平台)
- Embedding: BAAI/bge-small-zh-v1.5(本地)
- 向量库: Chroma
- 图: NetworkX
- RAG 框架: LangChain
- 数据源: PubMed E-utilities + KEGG REST API

## 目录结构

```
fetch_pubmed.py   PubMed 论文抓取
kegg_graph.py     KEGG 通路 → NetworkX 图
rag_hello.py      Naive RAG baseline
graphrag.py       双源 GraphRAG
smoke_test.py     环境验收
DECISIONS.md      关键技术选型与取舍(详细说明)
data/             抓回的文献和图谱
chroma_db/        向量库本地持久化
```

更多关于"为什么这么选 / 为什么不那么选"的细节在 `DECISIONS.md`,涵盖:
LLM 选型、embedding 选型、chunk 策略、检索参数、Prompt 工程、RAG 评估方法等。

## 已知缺陷 / TODO

- 实体抽取偶尔幻觉(LLM 自创基因名),需要更严格的代码层防护
- 论文量只有 10 篇,生产场景需要 100+ 篇才有真实检索质量
- 没接 reranker(BGE-reranker-v2-m3 应该接上)
- 没接 BM25 混合检索(纯向量对专有名词命中弱)
- 没建评估集(见 DECISIONS.md 第 9 节关于 RAG 评估方法)
- 还没做 Streamlit 前端,目前只有命令行
- 还没用 LangGraph 做 Agent(Naive RAG → ReAct Agent 是下一步)

## License

MIT

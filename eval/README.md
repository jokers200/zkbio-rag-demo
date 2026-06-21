# Eval — 离线评估框架

zkbio-rag-demo 的"度量能力"模块。**没有 eval = 改东西全凭感觉,有 eval = 每个改动可量化**。

## 文件说明

| 文件 | 作用 |
|---|---|
| `queries.jsonl` | 手写的 10 道测试题 — 7 篇论文反向出题 + 1 道负例 |
| `run_eval.py` | 跑完整 RAG pipeline,算 Recall@3 / 关键词命中率 / 负例拒答率 |
| `baseline.md` | 第一次 baseline 的详细分析,后续优化都和它对比 |
| `history.md` | 历次跑 eval 的精简记录,看一行能知道每次改动效果 |
| `results/*.json` | 每次跑的详细结果落盘,便于深挖某一题 |

## 用法

```bash
# 跑默认评估集
uv run python eval/run_eval.py

# 指定评估集 / 输出
uv run python eval/run_eval.py --queries eval/queries.jsonl --output eval/results/before-reranker.json
```

## 指标解释

- **Recall@3 (检索层)**: Top-3 检索的论文里,有多少比例命中期望的 PMID
- **关键词命中率 (生成层,近似 Faithfulness)**: 答案里有多少比例出现期望的关键词
- **负例拒答率 (guardrail)**: 对 corpus 里没有的问题,系统是否说"未检索到"(而不是硬编)

## 设计原则

1. **不需要懂生物业务**:期望关键词从论文摘要里抠原文字符串,做 string match
2. **可重复**:每次 commit 都跑一次,记录到 history.md
3. **失败可追溯**:results/*.json 保留每题的详细答案,便于 diff 不同版本

## 后续可加(v2)

- LLM-as-judge:让 GPT-4/Claude 当裁判判语义对错,补"字符串匹配测不到"的语义级失败
- 多指标聚合:RAGAs 框架(Faithfulness / Answer Relevance / Context Precision)
- CI 集成:GitHub Actions 跑 eval,指标低于阈值直接 fail PR

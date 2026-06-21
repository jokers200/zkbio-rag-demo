"""
zkbio-rag-demo 离线评估脚本

对 eval/queries.jsonl 中每个问题跑 graphrag.py 的 RAG pipeline,计算两个指标:
  - Recall@3 (检索层): Top-3 检索的 chunk 是否命中期望的 PMID
  - 关键词命中率 (生成层): 答案是否提到期望出现的关键词

每次跑会把详细结果写到 eval/results/<日期>.json,便于历史对比。

为什么这两个指标够用:
  - Recall@3 验证检索准不准 (向量检索 + 后续 reranker 都改这个)
  - 关键词命中率近似 Faithfulness (答案是否基于真实摘要,不胡编)
  - 两者都不需要"懂生物",只需要字符串匹配,完全可由非领域人员评估

用法:
  uv run python eval/run_eval.py
  uv run python eval/run_eval.py --queries eval/queries.jsonl
  uv run python eval/run_eval.py --output eval/results/custom-name.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# eval/ 是子目录,要让它能 import 父目录的 graphrag.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graphrag import (
    get_llm,
    get_paper_retriever,
    load_kegg_graph,
    graphrag_answer,
)


def evaluate_query(query: dict, llm, retriever, G) -> dict:
    """对一个问题跑 RAG,算指标。"""
    q_text = query["question"]
    expected_pmids = set(str(p) for p in query.get("expected_pmids", []))
    expected_keywords = [kw.lower() for kw in query.get("expected_keywords", [])]
    qtype = query.get("type", "factual")

    try:
        result = graphrag_answer(q_text, llm, retriever, G)
    except Exception as e:
        return {
            "id": query["id"],
            "question": q_text,
            "type": qtype,
            "error": f"{type(e).__name__}: {e}",
            "recall_at_3": None,
            "keyword_hit_rate": None,
            "refused": None,
            "retrieved_pmids": [],
            "answer": "",
        }

    # Recall@3
    retrieved_pmids = {str(d.metadata.get("pmid", "")) for d in result["papers"]}
    if expected_pmids:
        hit = len(expected_pmids & retrieved_pmids)
        recall_at_3 = hit / len(expected_pmids)
    else:
        recall_at_3 = None  # negative test: 没期望 PMID

    # 关键词命中率 (生成层 Faithfulness 近似)
    answer_lower = result["answer"].lower()
    if expected_keywords:
        kw_hits = sum(1 for kw in expected_keywords if kw in answer_lower)
        keyword_hit_rate = kw_hits / len(expected_keywords)
    else:
        keyword_hit_rate = None  # negative test: 没期望关键词

    # negative test: 答案应该拒答而不是硬编
    # 这些字眼出现 = 系统说"我没找到相关内容,不答"
    refused_markers = [
        "未检索到", "未找到", "未提及", "无相关", "没有相关", "没有提及",
        "无法回答", "无法基于", "知识库无法", "本知识库", "not mention", "no relevant",
    ]
    refused = any(m in answer_lower for m in refused_markers)

    return {
        "id": query["id"],
        "question": q_text,
        "type": qtype,
        "expected_pmids": list(expected_pmids),
        "retrieved_pmids": list(retrieved_pmids),
        "recall_at_3": recall_at_3,
        "expected_keywords": expected_keywords,
        "keyword_hit_rate": keyword_hit_rate,
        "refused": refused,
        "answer": result["answer"],
    }


def fmt(v):
    return "N/A" if v is None else f"{v:.2f}"


def print_summary(results: list[dict]) -> None:
    print("\n" + "=" * 88)
    print(f"{'ID':<6} {'类型':<10} {'Recall@3':<12} {'关键词命中':<14} {'是否拒答':<12}")
    print("-" * 88)

    rec_scores = []
    kw_scores = []

    for r in results:
        rec_scores.append(r["recall_at_3"]) if r["recall_at_3"] is not None else None
        kw_scores.append(r["keyword_hit_rate"]) if r["keyword_hit_rate"] is not None else None
        refused_str = "✓ 拒答" if r["refused"] else "× 硬答"
        print(
            f"{r['id']:<6} {r['type']:<10} {fmt(r['recall_at_3']):<12} "
            f"{fmt(r['keyword_hit_rate']):<14} {refused_str:<12}"
        )

    print("-" * 88)
    rec_vals = [s for s in rec_scores if s is not None]
    kw_vals = [s for s in kw_scores if s is not None]
    if rec_vals:
        print(f"  平均 Recall@3:        {sum(rec_vals)/len(rec_vals):.2%}  (n={len(rec_vals)})")
    if kw_vals:
        print(f"  平均 关键词命中率:    {sum(kw_vals)/len(kw_vals):.2%}  (n={len(kw_vals)})")

    # negative test 单独看
    neg = [r for r in results if r["type"] == "negative"]
    if neg:
        refused_count = sum(1 for r in neg if r["refused"])
        print(f"  负例拒答正确率:      {refused_count}/{len(neg)}  (应该拒答的题里实际拒答的比例)")

    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(description="zkbio-rag-demo 离线评估")
    parser.add_argument("--queries", default="eval/queries.jsonl", help="评估集 jsonl 路径")
    parser.add_argument("--output", default=None, help="结果输出路径 (默认 eval/results/<date>.json)")
    args = parser.parse_args()

    # 加载评估集
    queries_path = Path(args.queries)
    queries = [json.loads(line) for line in queries_path.open(encoding="utf-8")]
    print(f"[Setup] 加载 {len(queries)} 道题 from {queries_path}")

    # 起 RAG pipeline (只起一次,所有 query 共用)
    llm = get_llm()
    retriever = get_paper_retriever()
    G = load_kegg_graph()
    print(f"[Setup] RAG pipeline 就绪  (KEGG: {G.number_of_nodes()} 节点 / {G.number_of_edges()} 边)")

    # 跑每道题
    results = []
    for i, q in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] {q['id']}: {q['question'][:60]}")
        r = evaluate_query(q, llm, retriever, G)
        results.append(r)
        if "error" in r:
            print(f"    [ERROR] {r['error']}")
        else:
            print(
                f"    Recall@3={fmt(r['recall_at_3'])}  "
                f"KW={fmt(r['keyword_hit_rate'])}  "
                f"refused={'✓' if r['refused'] else '×'}"
            )

    # 总结表
    print_summary(results)

    # 落盘
    if args.output:
        out_path = Path(args.output)
    else:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        out_path = Path(f"eval/results/{date_str}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "queries_file": str(queries_path),
                "n_queries": len(queries),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Saved] 详细结果 → {out_path}")


if __name__ == "__main__":
    main()

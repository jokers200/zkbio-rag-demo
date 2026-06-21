# Eval History

每次跑完 `run_eval.py` 在此加一行,记录系统版本、改了什么、指标变化。

格式:
```
| 日期       | commit    | Recall@3 | KW 命中 | 负例拒答 | 改动说明 |
|---|---|---|---|---|---|
```

| 日期 | commit | Recall@3 | KW 命中 | 负例拒答 | 改动说明 |
|---|---|---|---|---|---|
| 2026-06-21 | (baseline) | 92.59% | 36.11% | 0/1 | 第一次 baseline,详细分析见 baseline.md |

## 当前已发现待修问题(按本次 eval)

1. **负例硬答** — 系统对 corpus 外问题(Q10 CRISPR)硬编答案,需要在 prompt 加强 anti-hallucination 约束
2. **关键词命中率虚低** — eval 集只有英文关键词,但 LLM 答案多用中文。需要 eval 集补中英对照
3. **抽象题 recall 弱** — Q1 类"常用方法有哪些"召回不完整,Phase 2c 接 reranker 应改善

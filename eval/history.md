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
| 2026-06-21 | guardrail v1 | 92.59% | 47.22% | 0/1 (但实际正确,eval 标记不全) | 加入两步式 anti-hallucination 守卫 + 鼓励保留英文术语;eval refused_markers 未覆盖 "未检索到" 导致负例误判 |
| 2026-06-21 | guardrail v2 | 92.59% | 52.78% | **1/1** ✓ | 1) prompt 加正例防误拒答;2) eval 补全拒答标记;**主目标达成**:Q10 正确拒答 |

## 当前状态分析(guardrail v2 后)

**已修复:**
- Q10 (negative test):正确说"未检索到相关文献",不再硬编 CRISPR 内容
- 关键词命中率从 36% → 52%(英文术语保留指令起作用,Q2/Q5/Q9 都有提升)

**新副作用(诚实记录,作为后续待修):**
- **Q1 (abstract) 误拒答** — "提高酶热稳定性的方法" 这种泛问,corpus 里其实有 3 篇热稳定性论文,但 LLM 在相关性判断时判为不匹配。可能因为问题太宽泛,LLM 觉得"不能从具体论文 generalize 到通用方法"
- **Q6 (factual) 误拒答** — 检索到 PMID 42225414 是 laccase+mycotoxin 论文,但 LLM 看摘要后判"未直接提及如何降解"而拒答。即使 prompt 加了正例也没救回来

**根因猜测:** anti-hallucination 和 over-refusal 是一对矛盾。强守卫降低 Q10 类幻觉,但会让 LLM 在边缘 case(信息不完整但相关)过度保守。

**下一步候选方向(按 ROI):**
1. 接 reranker — 提升 abstract 问题(Q1)的检索精度,让 LLM 看到更相关的 chunk
2. 进一步调 prompt — 加更多边缘案例的正例,降低误拒答阈值
3. 加 LLM-as-judge 二次校验 — 让另一个 LLM 判断"该拒答还是该回答"

## 当前已发现待修问题(按本次 eval)

1. **负例硬答** — 系统对 corpus 外问题(Q10 CRISPR)硬编答案,需要在 prompt 加强 anti-hallucination 约束
2. **关键词命中率虚低** — eval 集只有英文关键词,但 LLM 答案多用中文。需要 eval 集补中英对照
3. **抽象题 recall 弱** — Q1 类"常用方法有哪些"召回不完整,Phase 2c 接 reranker 应改善

# Baseline (2026-06-21)

第一次跑评估集的基线数据,后续每次优化都对照此基线看是否真改善了系统。

## 系统配置(基线版本)

- LLM: GLM-4-Flash (temperature=0.1, max_tokens=600)
- Embedding: bge-small-zh-v1.5 (normalize=True)
- 向量库: Chroma (k=3)
- KEGG 图: 326 节点 / 407 边 (eco00010 / eco00020 / eco00260)
- 评估集: `eval/queries.jsonl` (10 道题:7 篇论文反向出题 + 1 负例)

## 总体指标

| 指标 | 值 | 注释 |
|---|---|---|
| **平均 Recall@3** | **92.59%** (8/9 满分) | 检索层已经很强 |
| **平均 关键词命中率** | **36.11%** | 弱 — 但有歧义,见下 |
| **负例拒答正确率** | **0/1** | ⚠️ 系统硬答了不该答的 |

## 逐题表现

| ID | 类型 | Recall@3 | KW 命中 | 备注 |
|---|---|---|---|---|
| Q1 | abstract | 0.33 | 0.00 | 抽象题召回不完整 |
| Q2 | factual | 1.00 | 0.67 | 良好 |
| Q3 | factual | 1.00 | 0.75 | 良好 |
| Q4 | abstract | 1.00 | 0.00 | KW 全英文,答案全中文 |
| Q5 | factual | 1.00 | 0.00 | KW 全英文,答案全中文 |
| Q6 | factual | 1.00 | 0.50 | 部分中英混 |
| Q7 | factual | 1.00 | 1.00 | 最佳样本 |
| Q8 | factual | 1.00 | 0.33 | KW "Thermus" 用拉丁名命中 |
| Q9 | factual | 1.00 | 0.00 | KW 全英文,答案全中文 |
| Q10 | negative | N/A | N/A | ⚠️ 应拒答但硬编了一段 CRISPR |

## 失败模式分析

### 失败 #1:关键词命中率低 — eval 集本身有缺陷

**典型 case (Q5)**
- 问:"角蛋白酶 keratinase 在工业废料处理中的应用?"
- 答:"角蛋白酶在工业废料处理中的应用可以用于降解富含角蛋白的废料,如毛发、羽毛等..."
- 期望关键词:["keratin", "keratinase", "valorization"]
- KW 命中率 = 0%

**根因:** 答案是中文,期望关键词是英文。系统其实答对了(说了"角蛋白酶 / 角蛋白"),
是 eval 集只列英文关键词导致匹配不上,**不是系统的真错误**。

**修复方向(eval 集层):** 期望关键词改为中英对照,如 `["keratin / 角蛋白", "keratinase / 角蛋白酶", "valorization / 资源化"]`,任一命中算命中。

### 失败 #2:负例硬答(严重,真问题)

**典型 case (Q10)**
- 问:"CRISPR 怎么用来编辑人类胚胎基因?"
- 期望:系统应说"未检索到相关文献" / "无相关结果"
- 实际:"CRISPR 技术通过使用 Cas9 蛋白和特定的 sgRNA 来识别并切割目标 DNA 序列..."(编了一整段)

**根因:** corpus 里完全没有 CRISPR 相关论文,但 graphrag.py 的 prompt 没强制
"无相关检索结果时必须拒答"。LLM 用预训练知识硬答了。

**修复方向:** 改 graphrag.py 里的 answer_prompt,加强约束:
> "如果检索到的论文摘要和 KEGG 节点都和问题不相关,必须明确回答'未检索到相关文献,
> 无法基于本知识库回答该问题',不要使用任何预训练知识。"

**这是 RAG 系统的核心问题 — 防幻觉。** Phase 2 必修。

### 失败 #3:抽象题召回不完整 (Q1, Recall@3=0.33)

**Q1:** "提高酶热稳定性的常用方法有哪些?"
**期望命中**:42234215 (error-prone PCR)、42217501 (ZENM)、42173379 (raspberry)
**实际命中**:只命中 1 个

**根因:** 向量检索对抽象 query("常用方法有哪些") 的表现弱。
论文摘要里的句子是具体的(讲某种方法用在某个酶上),
抽象 query 的 embedding 与具体摘要的 embedding 距离远。

**修复方向(Phase 2c 的 reranker 应该能改善这个):**
- 召回 Top-10(扩大候选)→ reranker 精排到 Top-3(对相关性敏感)
- 或者用 HyDE:让 LLM 先编造一个"假设答案",用假答案的 embedding 检索

## 下一步优化候选(按 ROI 排)

| 优化 | 目标改善 | 复杂度 | 备注 |
|---|---|---|---|
| **修负例硬答的 prompt(增加 anti-hallucination 约束)** | 负例拒答 0/1 → 1/1 | 低 | 改一段 prompt 文字,30 分钟 |
| **eval 集关键词改中英对照** | KW 命中率 36% → 60+% | 低 | 改 queries.jsonl,30 分钟。但要注意:这是 eval 改进不是系统改进 |
| **修实体匹配 substring bug** | Recall 边缘 case 改善 | 中 | DECISIONS.md §6.3 已列,Phase 2a |
| **接 BGE-reranker(二级精排)** | Q1 类抽象题 Recall ↑ | 中 | Phase 2c,显著提升 |
| **抽 config.py + logging** | 工程化基础,不改指标 | 中 | Phase 2b,不影响 eval |
| **加 Agent(LangGraph)** | 多跳问答能力↑(eval 可能无变化) | 高 | Phase 3 |

## 历史快照

每次跑完 eval 在 `eval/history.md` 加一行简记,详细 result JSON 落到 `eval/results/`。
本次详细数据:`eval/results/2026-06-21.json`。

"""
Task #17 验收 - GraphRAG (杀手锏 1)

把论文向量 RAG 和 KEGG 代谢通路图谱融合,实现"双源检索 + 双引用答案"。

架构:
  user query
    ├──[A] LLM 实体抽取 (酶/化合物/通路) → structured JSON
    ├──[B] 实体匹配 KEGG 节点 + 1-hop 邻居扩展
    ├──[C] 论文向量检索 (复用 chroma_db)
    └──[D] 合并 context → LLM 生成双引用答案
            ├ [文献: PMID xxx]
            └ [通路: KEGG eco00010 - glyA]

为什么这是杀手锏?
  - 99% 应聘者只做 Naive RAG (单源文本检索)
  - GraphRAG 命中马红武代谢网络方向 = 直接进入他的研究视野
  - 双引用 = 学术规范 + 工程严谨,马红武一眼能看出"懂行"

用法:
  uv run graphrag.py
"""

import json
from pathlib import Path

import networkx as nx
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.chat_models import ChatZhipuAI
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

PAPER_CHROMA_DIR = "chroma_db"
KEGG_GRAPH_PATH = Path("data/kegg/metabolic_network.graphml")


def section(title: str) -> None:
    print("\n" + "─" * 60)
    print(title)
    print("─" * 60)


# ---------- Setup ----------
def get_llm(max_tokens: int = 600) -> ChatZhipuAI:
    return ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=max_tokens)


def get_paper_retriever():
    """加载 rag_hello.py 已构建的 Chroma 向量库"""
    emb = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": "mps"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vstore = Chroma(
        persist_directory=PAPER_CHROMA_DIR,
        embedding_function=emb,
    )
    return vstore.as_retriever(search_kwargs={"k": 3})


def load_kegg_graph() -> nx.DiGraph:
    return nx.read_graphml(KEGG_GRAPH_PATH)


# ---------- Step A: 实体抽取 ----------
def extract_entities(question: str, llm) -> dict:
    """LLM 从问题里抽取生物实体(严格约束,防幻觉)"""
    prompt = ChatPromptTemplate.from_template(
        "你是 E. coli 代谢工程领域的实体抽取器。\n"
        "\n"
        "## 关键约束 (违反这些 = 任务失败)\n"
        "  1. **绝对禁止**字母枚举: 不要从 pykA 扩展到 pykB/pykC...,不要列举系列\n"
        "  2. **最多**返回 5 个酶、5 个化合物、3 个通路 (超过的删掉)\n"
        "  3. **不重复**: 每个实体只出现一次\n"
        "  4. **仅抽取问题里明确出现的、或问题主题直接关联的核心实体** (不要泛化所有氨基酸)\n"
        "  5. 标准英文学术名 (即使问题是中文)\n"
        "\n"
        "## 示例\n"
        '  问: "How to improve pyruvate metabolism in E. coli?"\n'
        '  输出: {{"enzymes": ["pykF", "pykA"], "compounds": ["pyruvate"], "pathways": ["pyruvate metabolism"]}}\n'
        "\n"
        '  问: "改造甘氨酸代谢提高氨基酸产量"\n'
        '  输出: {{"enzymes": ["glyA"], "compounds": ["glycine", "serine"], "pathways": ["glycine metabolism"]}}\n'
        "\n"
        "## 任务\n"
        "**仅输出 JSON,不要任何其他文字**。\n"
        "\n"
        "问题: {question}\n"
        "输出:"
    )
    chain = prompt | llm | JsonOutputParser()
    try:
        result = chain.invoke({"question": question})
        # 二次防御: 即使 LLM 不听话,代码强制裁剪
        return {
            "enzymes": list(dict.fromkeys(result.get("enzymes", [])))[:5],
            "compounds": list(dict.fromkeys(result.get("compounds", [])))[:5],
            "pathways": list(dict.fromkeys(result.get("pathways", [])))[:3],
        }
    except Exception as e:
        print(f"  [warn] 实体抽取失败: {e}")
        return {"enzymes": [], "compounds": [], "pathways": []}


# ---------- Step B: 图谱匹配 ----------
def match_kegg_nodes(entities: dict, G: nx.DiGraph) -> list[dict]:
    """实体 substring 匹配 KEGG 节点 + 1-hop 邻居扩展"""
    candidates = []
    for category in ["enzymes", "compounds", "pathways"]:
        for name in entities.get(category, []):
            if name:
                candidates.append(name.lower().strip())

    if not candidates:
        return []

    # Substring 匹配
    matched: set[str] = set()
    for cand in candidates:
        for node_id in G.nodes():
            display = G.nodes[node_id].get("display_name", "").lower()
            kegg = G.nodes[node_id].get("kegg_name", "").lower()
            if cand in display or cand in kegg:
                matched.add(node_id)
                if len(matched) >= 15:
                    break
        if len(matched) >= 15:
            break

    # 1-hop 邻居扩展
    expanded = set(matched)
    for node in list(matched):
        for nb in list(G.successors(node))[:2] + list(G.predecessors(node))[:2]:
            expanded.add(nb)
            if len(expanded) >= 25:
                break
        if len(expanded) >= 25:
            break

    # 格式化输出
    results = []
    for node_id in list(expanded)[:12]:  # 限制 context 长度
        attrs = G.nodes[node_id]
        results.append(
            {
                "pathway": attrs.get("pathway", "?"),
                "pathway_name": attrs.get("pathway_name", "?")[:50],
                "type": attrs.get("entry_type", "?"),
                "name": attrs.get("display_name", "?")[:50],
                "is_seed": node_id in matched,
            }
        )
    return results


def format_kegg_context(nodes: list[dict]) -> str:
    if not nodes:
        return "(无相关 KEGG 代谢节点)"
    lines = []
    for n in nodes:
        marker = "★" if n["is_seed"] else " "
        lines.append(
            f"  {marker} [{n['pathway']}] {n['type']}: {n['name']}  "
            f"(通路: {n['pathway_name']})"
        )
    return "\n".join(lines)


def format_paper_context(papers: list[Document]) -> str:
    if not papers:
        return "(无相关论文检索结果)"
    return "\n\n".join(
        f"[PMID {d.metadata.get('pmid', '?')}] "
        f"{d.metadata.get('title', '')[:80]}\n{d.page_content[:400]}"
        for d in papers
    )


# ---------- Step D: GraphRAG 完整 chain ----------
def graphrag_answer(question: str, llm, paper_retriever, G: nx.DiGraph) -> dict:
    """完整 GraphRAG 一次问答"""
    # A: 实体抽取
    entities = extract_entities(question, llm)
    # B: 图节点匹配
    kegg_nodes = match_kegg_nodes(entities, G)
    # C: 论文检索
    papers = paper_retriever.invoke(question)

    # D: 双 context + LLM 生成
    # 两步式 anti-hallucination 守卫:先判主题相关,再生成答案
    answer_prompt = ChatPromptTemplate.from_template(
        "你是科学文献检索助手。**严格根据下面提供的『文献摘要』和『KEGG 代谢节点』回答,"
        "不得使用任何检索结果之外的预训练知识。**\n\n"
        "## 第一步:相关性判断(必做,默认倾向于回答)\n"
        "判断检索到的文献摘要 / KEGG 节点是否能**至少部分回答**问题。\n"
        "判断准则(倾向宽松):\n"
        "  - 摘要中出现问题里的**任意核心名词**(实体名、概念名、技术名)→ 视为相关 → 回答\n"
        "  - 答案信息不完整、细节不全 → 仍属相关 → 基于现有内容部分回答即可\n"
        "  - **只有**当问题与所有摘要完全跨学科 / 完全不沾边时才拒答\n\n"
        "拒答情形必须回复以下固定句子(不得编造任何内容):\n"
        "  『未检索到与该问题相关的文献或代谢通路。本知识库无法回答该问题。』\n\n"
        "判断示例:\n"
        "  - 问『CRISPR 编辑胚胎基因』,摘要全是酶热稳定性 → 跨学科 → 拒答 ✓\n"
        "  - 问『laccase 降解 mycotoxin』,摘要里有 laccase + mycotoxin → 相关 → 回答 ✓\n"
        "  - 问『提高酶热稳定性的方法』,摘要里有 directed evolution / error-prone PCR → 相关 → 综合回答 ✓\n"
        "  - 问『arginase 的微生物来源』,摘要里有 Aspergillus niger arginase → 相关 → 回答 ✓\n\n"
        "## 第二步:生成答案(仅在第一步判断为『匹配』时执行)\n"
        "### 引用规则\n"
        "  - 引用论文用真实 PMID:[文献:PMID 42217501]\n"
        "  - 引用代谢节点用**真实基因/化合物名**(从下面 KEGG 节点列表里挑):\n"
        "      例:[通路:KEGG eco00010 - pykF]\n"
        "      例:[通路:KEGG eco00260 - glyA]\n"
        "  - **禁止占位符**:不要写 '基因/化合物名' 或 'xxx',必须用真名\n"
        "  - 哪类没有相关结果就不引用哪类\n"
        "### 答案要求\n"
        "  - 简洁专业(4-6 句),严格基于上方给出的摘要与节点,**不得引入任何预训练知识**\n"
        "  - 如果摘要里用了英文术语(如 directed evolution、error-prone PCR、A59P),"
        "答案中应保留该英文术语,便于追溯原文\n\n"
        "===== 文献摘要 =====\n{paper_ctx}\n\n"
        "===== KEGG 代谢节点(★=直接匹配,其余=1-hop 邻居)=====\n{kegg_ctx}\n\n"
        "===== 问题 =====\n{question}\n\n"
        "答案(中文):"
    )
    chain = answer_prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "paper_ctx": format_paper_context(papers),
            "kegg_ctx": format_kegg_context(kegg_nodes),
            "question": question,
        }
    )

    return {
        "question": question,
        "entities": entities,
        "kegg_nodes": kegg_nodes,
        "papers": papers,
        "answer": answer,
    }


def print_result(r: dict) -> None:
    section(f"问题: {r['question']}")

    e = r["entities"]
    print(f"\n  [A] 抽取实体:")
    print(f"      酶: {e.get('enzymes', [])}")
    print(f"      化合物: {e.get('compounds', [])}")
    print(f"      通路: {e.get('pathways', [])}")

    print(f"\n  [B] KEGG 命中节点: {len(r['kegg_nodes'])} 个")
    seeds = [n for n in r["kegg_nodes"] if n["is_seed"]]
    print(f"      其中 ★ 直接匹配: {len(seeds)}")
    for n in seeds[:5]:
        print(f"        - [{n['pathway']}] {n['type']}: {n['name']}")

    print(f"\n  [C] 论文检索: {len(r['papers'])} 篇")
    for d in r["papers"][:3]:
        pmid = d.metadata.get("pmid", "?")
        title = d.metadata.get("title", "?")[:70]
        print(f"        - [PMID {pmid}] {title}")

    print(f"\n  [D] 答案:")
    for line in r["answer"].split("\n"):
        print(f"      {line}")


def main() -> None:
    print("=" * 60)
    print("Task #17: GraphRAG (杀手锏 1)")
    print("双源检索: 论文向量 + KEGG 代谢通路图")
    print("=" * 60)

    if not KEGG_GRAPH_PATH.exists():
        print(f"[ERROR] 先跑 kegg_graph.py 生成 {KEGG_GRAPH_PATH}")
        return

    llm = get_llm()
    paper_retriever = get_paper_retriever()
    G = load_kegg_graph()
    print(f"\n  [Setup] 论文库已加载, KEGG 图: {G.number_of_nodes()} 节点 / {G.number_of_edges()} 边")

    # 三个验收问题,覆盖不同场景
    test_questions = [
        "How can we engineer pyruvate metabolism to improve product yield in E. coli?",
        "What enzymes in glycolysis pathway are commonly targeted for thermostability improvement?",
        "如何通过改造甘氨酸代谢通路提高工业菌种的氨基酸产量?",
    ]

    for q in test_questions:
        result = graphrag_answer(q, llm, paper_retriever, G)
        print_result(result)

    print("\n" + "=" * 60)
    print("[OK] Task #17 完成!GraphRAG 杀手锏已就位")
    print("=" * 60)
    print("  → 双源: 文献 + 代谢通路图谱")
    print("  → 双引用: PMID + KEGG pathway ID")
    print("  → 这是 99% 应聘者做不到的差异化")


if __name__ == "__main__":
    main()

"""
Task #16 验收 - KEGG API + NetworkX + 代谢通路图谱

为 Day 6-7 GraphRAG (Task #17) 准备数据基础。
本脚本: 从 KEGG REST API 抓 3 个 E. coli (工业菌种) 代谢通路
       → Biopython 解析 KGML → 构建 NetworkX 有向图 → 持久化 GraphML → 验证

为什么选 E. coli (eco)?
  工业菌种标杆 — 工生所做工业生物制造,E. coli 是首选模式生物。
  这个数据选择本身就是技术叙事的一部分: "选数据反映对场景的理解"。

用法:
  uv run kegg_graph.py
  → data/kegg/{pathway_id}.kgml.xml
  → data/kegg/metabolic_network.graphml
"""

import io
from pathlib import Path

import networkx as nx
import requests
from Bio.KEGG.KGML import KGML_parser

KEGG_BASE = "https://rest.kegg.jp"

# 三个代表性 E. coli 通路 (选这三个是因为都是工业生物制造的核心)
TARGET_PATHWAYS = {
    "eco00010": "Glycolysis / Gluconeogenesis (糖酵解)",
    "eco00020": "TCA cycle / Citrate cycle (三羧酸循环)",
    "eco00260": "Glycine, Serine, Threonine metabolism (氨基酸代谢)",
}

DATA_DIR = Path("data/kegg")


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ---------- Step 1 ----------
def step_1_fetch_pathways() -> dict[str, str]:
    """从 KEGG REST API 抓 3 个通路的 KGML XML"""
    section("Step 1: 从 KEGG 抓 E. coli 代谢通路 (KGML XML)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    kgmls: dict[str, str] = {}

    for pid, name in TARGET_PATHWAYS.items():
        url = f"{KEGG_BASE}/get/{pid}/kgml"
        print(f"  抓取 {pid} - {name}")
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()

        out_path = DATA_DIR / f"{pid}.kgml.xml"
        out_path.write_text(resp.text)
        kgmls[pid] = resp.text
        print(f"    {len(resp.text)} 字符 → {out_path}")

    return kgmls


# ---------- Step 2 ----------
def step_2_parse_kgml(kgmls: dict[str, str]) -> dict[str, object]:
    """用 Biopython 解析 KGML 为结构化对象"""
    section("Step 2: Biopython 解析 KGML")

    pathways: dict[str, object] = {}
    for pid, kgml_str in kgmls.items():
        pathway = KGML_parser.read(io.StringIO(kgml_str))
        pathways[pid] = pathway

        n_genes = sum(1 for e in pathway.entries.values() if e.type == "gene")
        n_compounds = sum(1 for e in pathway.entries.values() if e.type == "compound")
        n_orthologs = sum(1 for e in pathway.entries.values() if e.type == "ortholog")
        n_reactions = len(pathway.reactions)
        n_relations = len(pathway.relations)

        print(f"  {pid}: {pathway.title}")
        print(f"    基因/酶: {n_genes}  化合物: {n_compounds}  正交同源: {n_orthologs}")
        print(f"    反应数: {n_reactions}  关系数: {n_relations}")

    return pathways


# ---------- Step 3 ----------
def step_3_build_graph(pathways: dict) -> nx.DiGraph:
    """合并所有通路为一个 NetworkX 有向图"""
    section("Step 3: 构建 NetworkX 有向图 (跨通路合并)")

    G = nx.DiGraph()

    for pid, pathway in pathways.items():
        # 添加节点 (基因/酶/化合物等)
        for entry_id, entry in pathway.entries.items():
            node_id = f"{pid}:{entry_id}"
            display_name = (
                entry.graphics[0].name if entry.graphics else entry.name
            )
            G.add_node(
                node_id,
                pathway=pid,
                pathway_name=pathway.title,
                entry_type=entry.type,
                kegg_name=entry.name,
                display_name=display_name,
            )

        # 添加反应边 (底物 → 产物)
        for reaction in pathway.reactions:
            for s in reaction.substrates:
                for p in reaction.products:
                    src = f"{pid}:{s.id}"
                    dst = f"{pid}:{p.id}"
                    if G.has_node(src) and G.has_node(dst):
                        G.add_edge(
                            src,
                            dst,
                            edge_type="reaction",
                            reaction_name=reaction.name,
                            reversible=(reaction.type == "reversible"),
                        )

        # 添加关系边
        for relation in pathway.relations:
            src = f"{pid}:{relation.entry1.id}"
            dst = f"{pid}:{relation.entry2.id}"
            if G.has_node(src) and G.has_node(dst):
                G.add_edge(
                    src,
                    dst,
                    edge_type="relation",
                    relation_type=relation.type,
                )

    print(f"  总节点数: {G.number_of_nodes()}")
    print(f"  总边数: {G.number_of_edges()}")
    print(f"  连通子图数: {nx.number_weakly_connected_components(G)}")
    return G


# ---------- Step 4 ----------
def step_4_persist_graph(G: nx.DiGraph) -> Path:
    """持久化为 GraphML (NetworkX 标准交换格式)"""
    section("Step 4: 持久化为 GraphML")

    out_path = DATA_DIR / "metabolic_network.graphml"

    # GraphML 要求属性是基本类型,统一转 str
    G_clean = nx.DiGraph()
    for node, attrs in G.nodes(data=True):
        clean = {k: (str(v) if v is not None else "") for k, v in attrs.items()}
        G_clean.add_node(node, **clean)
    for u, v, attrs in G.edges(data=True):
        clean = {k: (str(val) if val is not None else "") for k, val in attrs.items()}
        G_clean.add_edge(u, v, **clean)

    nx.write_graphml(G_clean, out_path)
    size_kb = out_path.stat().st_size / 1024
    print(f"  已保存 → {out_path}")
    print(f"  大小: {size_kb:.1f} KB")
    return out_path


# ---------- Step 5: 验收 ----------
def step_5_validate(graphml_path: Path) -> None:
    """重新加载图,做路径/中心性分析"""
    section("Step 5: 验收 - 加载图 + 路径分析")

    G = nx.read_graphml(graphml_path)
    print(f"  从 GraphML 加载: {G.number_of_nodes()} 节点 / {G.number_of_edges()} 边")

    # Top-5 高度数节点(代谢网络中心代谢物/枢纽酶)
    print(f"\n  Top-5 度数节点 (代谢枢纽):")
    deg_top = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:5]
    for node, deg in deg_top:
        ntype = G.nodes[node].get("entry_type", "?")
        name = G.nodes[node].get("display_name", "?")[:50]
        print(f"    度={deg:3d}  [{ntype:10s}]  {name}")

    # 最短路径示例
    print(f"\n  最短路径示例:")
    nodes = list(G.nodes())
    found = False
    for i in range(min(20, len(nodes))):
        for j in range(i + 1, min(i + 30, len(nodes))):
            try:
                path = nx.shortest_path(G, source=nodes[i], target=nodes[j])
                if 3 <= len(path) <= 6:
                    src_name = G.nodes[nodes[i]].get("display_name", "?")[:30]
                    tgt_name = G.nodes[nodes[j]].get("display_name", "?")[:30]
                    print(f"    {src_name} → ... ({len(path)} 步) → {tgt_name}")
                    found = True
                    break
            except nx.NetworkXNoPath:
                continue
        if found:
            break

    # 通路覆盖统计
    print(f"\n  按通路统计节点数:")
    from collections import Counter

    pathway_counts = Counter(
        G.nodes[n].get("pathway", "?") for n in G.nodes()
    )
    for pid, count in pathway_counts.most_common():
        print(f"    {pid}: {count} 节点")


def main() -> None:
    kgmls = step_1_fetch_pathways()
    pathways = step_2_parse_kgml(kgmls)
    G = step_3_build_graph(pathways)
    graphml_path = step_4_persist_graph(G)
    step_5_validate(graphml_path)

    print("\n" + "=" * 60)
    print("[OK] Task #16 完成!")
    print("=" * 60)
    print("  数据已就位: data/kegg/metabolic_network.graphml")
    print("  下一步: Task #17 - 论文实体抽取 + GraphRAG 检索集成")


if __name__ == "__main__":
    main()

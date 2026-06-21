"""
Task #2 验收 + D3 数据准备 二合一脚本

用 PubMed E-utilities API 抓 "industrial enzyme" 主题的论文摘要,
保存为 JSONL 格式 (每行一个 JSON,RAG 业界标准格式)。

用法:
  uv run fetch_pubmed.py
  → data/pubmed_industrial_enzyme.jsonl

学习要点 (对照 PYTHON_QUICK.md 看):
  - pathlib (§6)         - Path("data") / "x.jsonl"
  - Pydantic v2 (§4)     - class Article(BaseModel)
  - 类型提示 (§1-3)       - list[Article], str | None
  - with 语句 (§7)        - with file.open("w") as f
  - f-string (§9)        - print(f"...")
"""

from __future__ import annotations  # 兼容旧 Python 的 | 语法 (实际不需要,Python 3.10+ 原生支持)

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pymed import PubMed

load_dotenv()


class Article(BaseModel):
    """一篇 PubMed 论文的元数据 + 摘要。

    类似 Swift 的 struct Article: Codable
    """

    pmid: str = Field(description="PubMed 唯一 ID")
    title: str
    abstract: str | None = None
    publication_date: str | None = None
    authors: list[str] = []
    journal: str | None = None

    def is_useful(self) -> bool:
        """摘要太短的论文对 RAG 用处不大,过滤掉。"""
        return self.abstract is not None and len(self.abstract) >= 200


def fetch_articles(query: str, max_results: int = 10) -> list[Article]:
    """从 PubMed 抓论文。

    Args:
        query: 检索词,e.g. "industrial enzyme engineering"
        max_results: 抓多少篇

    Returns:
        Article 列表
    """
    pubmed = PubMed(
        tool="zkbio-rag-demo",
        email=os.getenv("NCBI_EMAIL", "anonymous@example.com"),
    )

    print(f"  查询: {query!r}, 数量: {max_results}")
    results = pubmed.query(query, max_results=max_results)

    articles: list[Article] = []
    for r in results:
        # pymed 返回的 pubmed_id 可能含换行,只取第一行
        pmid = str(r.pubmed_id).split("\n")[0].strip() if r.pubmed_id else ""

        # authors 是 [{"lastname": ..., "firstname": ..., ...}] 结构
        author_names: list[str] = []
        if r.authors:
            for a in r.authors:
                last = a.get("lastname") or ""
                first = a.get("firstname") or ""
                if last:
                    author_names.append(f"{last}, {first}".strip(", "))

        article = Article(
            pmid=pmid,
            title=(r.title or "").strip(),
            abstract=r.abstract.strip() if r.abstract else None,
            publication_date=str(r.publication_date) if r.publication_date else None,
            authors=author_names,
            journal=getattr(r, "journal", None),
        )
        articles.append(article)

    return articles


def save_jsonl(articles: list[Article], out_path: Path) -> None:
    """保存为 JSONL (每行一个 JSON 对象,业界标准格式)。

    JSONL 优点: 流式读写、不需要全部加载到内存、git diff 友好。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(a.model_dump_json() + "\n")


def main() -> None:
    query = "protein engineering thermostable enzyme"
    out_path = Path("data") / "pubmed_industrial_enzyme.jsonl"

    print(f"[1/3] 抓取 PubMed 论文...")
    articles = fetch_articles(query, max_results=10)
    print(f"      共抓到 {len(articles)} 篇")

    print(f"[2/3] 过滤太短的摘要...")
    useful = [a for a in articles if a.is_useful()]
    print(f"      保留 {len(useful)} 篇(摘要 ≥ 200 字符)")

    print(f"[3/3] 保存到 {out_path}")
    save_jsonl(useful, out_path)

    print(f"\n[OK] Task #2 完成!")
    print(f"\n样本预览 (前 3 篇标题):")
    for i, a in enumerate(useful[:3], 1):
        title = a.title[:80] + "..." if len(a.title) > 80 else a.title
        print(f"  {i}. [{a.pmid}] {title}")


if __name__ == "__main__":
    main()

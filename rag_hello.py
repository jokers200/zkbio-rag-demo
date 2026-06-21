"""
Task #4 验收 - 完整 RAG (Retrieval-Augmented Generation) Pipeline

5 步走完整流程,跑通 = demo 核心架构完成,D3-D4 是优化和包装。

  load → split → embed+store → retrieve → augment+generate
   ↑       ↑        ↑            ↑              ↑
  论文   切chunk   向量化      向量检索      LCEL 拼成最终回答

为什么 RAG?
  纯 LLM 不知道 PubMed 论文里的内容(训练截止前的论文也不一定记得细节)。
  RAG = "把相关论文片段塞进 prompt,让 LLM 基于事实回答"。
  这是企业级 LLM 应用的主流架构。

用法:
  uv run rag_hello.py
"""

import json
import shutil
from pathlib import Path

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.chat_models import ChatZhipuAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DATA_FILE = Path("data/pubmed_industrial_enzyme.jsonl")
CHROMA_DIR = "chroma_db"


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ---------- Step 1 ----------
def step_1_load() -> list[Document]:
    """读 jsonl → LangChain Document 列表

    Document 是 LangChain 的统一数据载体:
      - page_content: str  (要被检索的文本)
      - metadata: dict     (附加信息,会跟着 chunk 走到最后,用于引用追溯)
    """
    section("Step 1: load — 加载论文为 Document")

    docs: list[Document] = []
    with DATA_FILE.open() as f:
        for line in f:
            paper = json.loads(line)
            abstract = paper.get("abstract") or ""
            if not abstract:
                continue
            doc = Document(
                page_content=f"Title: {paper['title']}\n\nAbstract: {abstract}",
                metadata={
                    "pmid": paper["pmid"],
                    "title": paper["title"][:120],
                    "authors": ", ".join(paper.get("authors", [])[:3]),
                },
            )
            docs.append(doc)

    print(f"  加载 {len(docs)} 篇论文")
    print(f"  样本 metadata: {docs[0].metadata}")
    return docs


# ---------- Step 2 ----------
def step_2_split(docs: list[Document]) -> list[Document]:
    """切 chunk

    为什么切?
      1. embedding 模型有 token 长度上限 (bge-small 是 512 token)
      2. 长文档整体向量化会"平均掉"局部信息,丢失精度
      3. LLM context 也有限,只塞最相关的几个 chunk 进去

    RecursiveCharacterTextSplitter:
      按 separators 顺序尝试切分(段落 → 行 → 句 → 词),保证语义边界完整。

    chunk_size / overlap 是工程经验:
      - 太小: 上下文断裂,LLM 看不到连贯信息
      - 太大: 检索粒度变粗,精度下降
      - overlap: 相邻 chunk 重叠部分,避免句子被切断
    """
    section("Step 2: split — 切分成可检索的 chunk")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    print(f"  {len(docs)} 篇论文 → {len(chunks)} 个 chunk")
    print(f"  平均 chunk 长度: {sum(len(c.page_content) for c in chunks) // len(chunks)} 字符")
    print(f"\n  样本 chunk[0]:")
    print(f"    {chunks[0].page_content[:200]}...")
    return chunks


# ---------- Step 3 ----------
def step_3_embed_and_store(chunks: list[Document]) -> Chroma:
    """向量化 + 存进 Chroma

    embedding 把文本变成 512 维 float 向量(bge-small-zh)。
    语义相近的文本,向量空间里也相近(余弦相似度高)。

    Chroma 是开源向量数据库:
      - 持久化到磁盘(本地 sqlite + parquet)
      - 支持元数据过滤
      - demo 用足够,生产可换 Milvus / Qdrant / Pinecone
    """
    section("Step 3: embed + store — 向量化并存入 Chroma")

    chroma_path = Path(CHROMA_DIR)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
        print(f"  清掉旧库 {CHROMA_DIR}/")

    emb = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": "mps"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"  embedding 模型: BAAI/bge-small-zh-v1.5 (512 维, 本地, 离线)")
    print(f"  注意: 论文是英文,这个模型主训中文。跨语言检索会损失精度,")
    print(f"        生产场景应换 BAAI/bge-m3 (多语言, 1.3GB)。先跑通看效果。")

    print(f"  向量化 {len(chunks)} 个 chunk...")
    vstore = Chroma.from_documents(
        documents=chunks,
        embedding=emb,
        persist_directory=CHROMA_DIR,
    )
    print(f"  已持久化到 {CHROMA_DIR}/")
    return vstore


# ---------- Step 4 ----------
def step_4_retrieve(vstore: Chroma) -> None:
    """检索:语义相似度搜索

    similarity_search(query, k=N):
      - 把 query 也 embedding 成向量
      - 在向量库里找 cosine 最高的 Top-K
      - 不是关键词匹配,是语义匹配(同义词、概念关联都能命中)
    """
    section("Step 4: retrieve — 检索测试")

    queries = [
        "thermostable enzyme engineering",
        "metagenomic analysis",
        "carbon fixation pathway",
    ]
    for q in queries:
        results = vstore.similarity_search(q, k=2)
        print(f"\n  查询: {q!r}")
        for i, doc in enumerate(results, 1):
            snippet = doc.page_content[:120].replace("\n", " ")
            pmid = doc.metadata.get("pmid", "?")
            print(f"    Top-{i} [PMID {pmid}]: {snippet}...")


# ---------- Step 5: 验收 ----------
def step_5_full_rag_chain(vstore: Chroma) -> None:
    """完整 RAG chain (LCEL) — 这就是验收

    LCEL 结构:
        question  ─┬─→ retriever ──→ format_docs ──┐
                   │                                ├─→ prompt ─→ llm ─→ parser
                   └────────────────────────────────┘
                            (question 同时喂给 prompt)

    用 RunnableParallel-like 的 dict 写法实现"分支并行"。
    """
    section("Step 5: 完整 RAG chain (LCEL) — 验收")

    retriever = vstore.as_retriever(search_kwargs={"k": 3})

    def format_docs(docs: list[Document]) -> str:
        """把检索到的 chunk 拼成带引用的 context 字符串"""
        return "\n\n---\n\n".join(
            f"[PMID {doc.metadata.get('pmid', '?')}] "
            f"{doc.metadata.get('title', '')}\n"
            f"{doc.page_content}"
            for doc in docs
        )

    prompt = ChatPromptTemplate.from_template(
        "你是工业生物制造研究助手。请基于以下论文摘要,用中文回答用户问题。\n"
        "要求:\n"
        "  1. 回答简洁(3-5 句话),基于摘要内容,不要编造\n"
        "  2. 末尾用 [PMID xxx, xxx] 格式标注引用的论文\n"
        "  3. 如果摘要中没有答案,直接说'检索到的摘要中未提及'\n\n"
        "---\n论文摘要:\n{context}\n---\n\n"
        "问题: {question}\n\n"
        "答案:"
    )
    llm = ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=500)

    # 这就是完整的 RAG chain
    chain = (
        {
            "context": retriever | format_docs,  # question 经 retriever → 文档 → 格式化
            "question": RunnablePassthrough(),    # question 原样传到 prompt
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    questions = [
        "热稳定酶有哪些工程改造的方法?",
        "什么是宏基因组,在工业生物研究里怎么用?",
        "这些论文里提到了哪些工业酶?",
    ]
    for q in questions:
        print(f"\n  问: {q}")
        answer = chain.invoke(q)
        print(f"  答: {answer}")


def main() -> None:
    if not DATA_FILE.exists():
        print(f"先跑 fetch_pubmed.py 生成 {DATA_FILE}")
        return

    docs = step_1_load()
    chunks = step_2_split(docs)
    vstore = step_3_embed_and_store(chunks)
    step_4_retrieve(vstore)
    step_5_full_rag_chain(vstore)

    print("\n" + "=" * 60)
    print("[OK] Task #4 完成!RAG 核心 pipeline 跑通")
    print("=" * 60)
    print("  → 你的 demo 架构已就位")
    print("  → D3-D4 只是: 加大数据量 (50-100 篇) + 优化 prompt + 包 Streamlit 界面")


if __name__ == "__main__":
    main()

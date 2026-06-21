"""
Task #3 验收 - LangChain LCEL (LangChain Expression Language) Hello World

LCEL 是 LangChain 的核心抽象,用 `|` 操作符串联组件,类似:
  - Swift Combine 的 .map { ... }.flatMap { ... } 链
  - SwiftUI 的 view modifier 链  Text("x").padding().background()
  - Unix pipe 的 cat file | grep | wc

5 个渐进示例,从最简到完整,跑通 = 理解 LangChain 核心。

用法:
  uv run lcel_hello.py
"""

import json
from pathlib import Path

from dotenv import load_dotenv

from langchain_community.chat_models import ChatZhipuAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel

load_dotenv()


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ---------- Example 1 ----------
def example_1_simplest() -> None:
    """最简: 直接调用 LLM,不用 LCEL"""
    section("Example 1: 直接调 LLM (baseline,没用 LCEL)")

    llm = ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=120)
    resp = llm.invoke("用一句话解释什么是工业酶")
    print(f"返回类型: {type(resp).__name__}")
    print(f"内容: {resp.content}")


# ---------- Example 2 ----------
def example_2_lcel_basic() -> None:
    """LCEL 三件套: prompt | llm | parser

    这是 LangChain 应用 80% 的基础结构。
    | 串联,数据从左流到右,每段是 Runnable。
    """
    section("Example 2: LCEL 三件套 prompt | llm | parser")

    prompt = ChatPromptTemplate.from_template(
        "用三句话解释 {concept},每句不超过 20 字。"
    )
    llm = ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=200)
    parser = StrOutputParser()  # AIMessage → str

    chain = prompt | llm | parser  # ← LCEL,关键就这一行

    print(f"chain 类型: {type(chain).__name__}")
    print(f"chain 结构: {' | '.join(type(s).__name__ for s in [prompt, llm, parser])}")

    result = chain.invoke({"concept": "PubMed"})
    print(f"\n结果:\n{result}")


# ---------- Example 3 ----------
def example_3_multi_var_chat_template() -> None:
    """多变量 + system/user 角色"""
    section("Example 3: ChatPromptTemplate 多变量 + system/user 角色")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个 {role},用专业但通俗的语言回答。"),
            ("user", "用 3 句话讲一下: {topic}"),
        ]
    )
    chain = (
        prompt
        | ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=200)
        | StrOutputParser()
    )

    result = chain.invoke(
        {
            "role": "生物化学教授",
            "topic": "酶的热稳定性如何提升",
        }
    )
    print(result)


# ---------- Example 4 ----------
def example_4_parallel() -> None:
    """并行执行 (RunnableParallel)

    类似 Swift Combine 的 Publishers.Zip(...)
    """
    section("Example 4: 并行执行 (RunnableParallel)")

    llm = ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=100)
    parser = StrOutputParser()

    chain_zh = (
        ChatPromptTemplate.from_template("用中文一句话解释 {x}") | llm | parser
    )
    chain_en = (
        ChatPromptTemplate.from_template("Explain {x} in English, 1 sentence")
        | llm
        | parser
    )

    parallel = RunnableParallel(zh=chain_zh, en=chain_en)
    result = parallel.invoke({"x": "thermostable enzyme"})

    print(f"中文: {result['zh']}")
    print(f"English: {result['en']}")


# ---------- Example 5: 验收 ----------
def example_5_acceptance() -> None:
    """验收任务: 读 fetch_pubmed.py 抓的论文,LCEL chain 总结成 3 句话"""
    section("Example 5: 验收 - 论文摘要 → 3 句中文总结 chain")

    data_file = Path("data/pubmed_industrial_enzyme.jsonl")
    if not data_file.exists():
        print(f"[ERROR] 先跑 fetch_pubmed.py 生成 {data_file}")
        return

    with data_file.open() as f:
        first = json.loads(f.readline())

    abstract = first.get("abstract", "")
    title = first.get("title", "")
    pmid = first.get("pmid", "")

    print(f"PMID: {pmid}")
    print(f"标题: {title}")
    print(f"摘要长度: {len(abstract)} 字符\n")

    prompt = ChatPromptTemplate.from_template(
        "你是生物医学论文阅读助手。"
        "请用中文将以下英文论文摘要总结成 3 句话,每句不超过 35 字。"
        "三句话分别覆盖: (1) 研究对象/背景  (2) 使用的方法  (3) 主要发现/结论。\n\n"
        "摘要:\n{abstract}"
    )
    llm = ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=400)
    chain = prompt | llm | StrOutputParser()

    summary = chain.invoke({"abstract": abstract})
    print(f"中文总结:\n{summary}")


if __name__ == "__main__":
    example_1_simplest()
    example_2_lcel_basic()
    example_3_multi_var_chat_template()
    example_4_parallel()
    example_5_acceptance()
    print("\n[OK] Task #3 完成!理解了 LCEL,后面 RAG / Agent 都是这个模式的扩展。")

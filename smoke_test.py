"""
Task #1 验收脚本:验证环境搭建完成。
跑通这个 = Task #1 完成。

用法:
  cd ~/work/job-search/zkbio-rag-demo
  cp .env.example .env  # 然后编辑 .env 填入 ZHIPUAI_API_KEY
  uv run smoke_test.py
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()


def check(name: str, ok: bool, detail: str = "") -> bool:
    icon = "[OK]" if ok else "[FAIL]"
    print(f"{icon} {name}" + (f" — {detail}" if detail else ""))
    return ok


def main() -> int:
    failures = 0

    # 1. Python 版本
    py = sys.version_info
    failures += not check(
        "Python 版本",
        py.major == 3 and py.minor == 11,
        f"实际: {py.major}.{py.minor}.{py.micro} (期望 3.11.x)",
    )

    # 2. 关键包能否 import
    pkgs = [
        ("langchain", "langchain"),
        ("langchain_community", "langchain-community"),
        ("langchain_chroma", "langchain-chroma"),
        ("langchain_huggingface", "langchain-huggingface"),
        ("chromadb", "chromadb"),
        ("pymed", "pymed"),
        ("pypdf", "pypdf"),
        ("streamlit", "streamlit"),
        ("jwt", "pyjwt"),
    ]
    for mod, pkg in pkgs:
        try:
            __import__(mod)
            check(f"import {mod}", True, pkg)
        except ImportError as e:
            failures += not check(f"import {mod}", False, f"{pkg} 未装: {e}")

    # 3. API key
    key = os.getenv("ZHIPUAI_API_KEY", "")
    failures += not check(
        "ZHIPUAI_API_KEY",
        len(key) > 20 and "." in key,
        f"长度 {len(key)}" if key else "未设置 — 检查 .env",
    )

    if failures:
        print(f"\n失败 {failures} 项,先解决再继续 Task #2")
        return 1

    # 4. 真实调用 GLM-4-Flash (免费模型)
    print("\n调用 GLM-4-Flash 测试...")
    try:
        from langchain_community.chat_models import ChatZhipuAI

        llm = ChatZhipuAI(model="glm-4-flash", temperature=0.1, max_tokens=80)
        resp = llm.invoke("用一句中文回答: 工业酶的两个常见应用领域是什么?")
        check("GLM-4-Flash 调用", True, f"响应: {resp.content[:80]}")
    except Exception as e:
        check("GLM-4-Flash 调用", False, f"错误: {e}")
        return 1

    # 5. 本地 embedding 模型 (BAAI/bge-small-zh-v1.5)
    # 首次运行会下载模型 (~100MB),之后从本地缓存加载
    print("\n加载本地 embedding (BAAI/bge-small-zh-v1.5)...")
    print("  首次运行需下载 ~100MB 模型,后续启动秒开")
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        emb = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-zh-v1.5",
            model_kwargs={"device": "mps"},  # Apple Silicon GPU 加速
            encode_kwargs={"normalize_embeddings": True},
        )
        vec = emb.embed_query("工业酶在洗涤剂中的应用")
        check("本地 embedding 调用", True, f"向量维度: {len(vec)} (期望 512)")
    except Exception as e:
        check("本地 embedding 调用", False, f"错误: {e}")
        return 1

    print("\nTask #1 完成!可以进入 Task #2")
    return 0


if __name__ == "__main__":
    sys.exit(main())

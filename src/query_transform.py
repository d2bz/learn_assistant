"""
Query Transform 模块 - Query Rewrite + Multi Query

使用一次 LLM 调用同时完成：
1. Query Rewrite：将口语化问题改写为学术化表述
2. Multi Query：从改写后的 query 扩展生成 4-5 个多角度检索 query

流程：
  用户问题 → [LLM: 改写 + 多查询扩展] → rewritten_query + multi_queries
"""

from __future__ import annotations

import re
from typing import TypedDict

QUERY_TRANSFORM_PROMPT = """你是教材学习助手。请完成以下两个任务：

1. 将学生的问题改写成适合教材检索的学术化表述
2. 基于改写后的问题，生成4-5个不同的检索查询

要求：
- 改写时补全专业术语，提取核心概念，不增加教材中不存在的新知识
- 每个检索查询从不同角度切入（定义、原理、条件、应用等）
- 直接输出以下格式，不要额外解释：

【改写后查询】
{{改写后的学术化表述}}

【多角度检索查询】
1. 查询1
2. 查询2
3. 查询3
4. 查询4
5. 查询5

问题：{question}"""


class QueryTransformOutput(TypedDict):
    """Query Transform 的输出结构"""
    rewritten_query: str
    multi_queries: list[str]


def _parse_llm_output(raw_output: str) -> tuple[str, list[str]]:
    """
    从 LLM 原始输出中解析出改写后查询和多角度查询列表。

    Returns:
        (rewritten_query, multi_queries)
    """
    rewritten_query = ""
    queries: list[str] = []

    rewritten_pattern = r"【改写后查询】\s*\n?(.*?)(?=\n【|\Z)"
    m = re.search(rewritten_pattern, raw_output, re.DOTALL)
    if m:
        rewritten_query = m.group(1).strip()

    multi_pattern = r"【多角度检索查询】\s*\n?(.*?)(?:\n【|\Z)"
    m = re.search(multi_pattern, raw_output, re.DOTALL)
    if m:
        lines = m.group(1).strip().split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^\d+[.、)]\s*", "", line)
            if line:
                queries.append(line)

    return rewritten_query, queries


def _supplement_queries(rewritten: str, llm_queries: list[str]) -> list[str]:
    """
    规则化补全策略：当 LLM 返回不足 4 个查询时，补充查询。

    策略：
    1. 基础查询：改写后的完整表述
    2. 核心概念提取：去掉长修饰语
    3. 高频词变体：添加 "定义"、"原理"、"条件" 等后缀
    """
    queries = list(llm_queries)

    if rewritten and rewritten not in queries:
        queries.insert(0, rewritten)

    core = re.sub(r"的.{0,20}(过程|原理|方法|机制|条件|定义|应用)", "", rewritten)
    core = core.strip("，。！？、. ")
    if core and core != rewritten and core not in queries:
        queries.append(core)

    for suffix in ["定义", "原理", "条件"]:
        variant = rewritten + suffix
        if variant not in queries:
            queries.append(variant)

    seen = set()
    unique_queries = []
    for q in queries:
        if q and q not in seen:
            seen.add(q)
            unique_queries.append(q)

    return unique_queries[:5]


def transform_query(question: str) -> QueryTransformOutput:
    """
    主入口：用一次 LLM 调用完成 Query Rewrite + Multi Query。

    Args:
        question: 用户原始问题（口语化）

    Returns:
        QueryTransformOutput，包含 rewritten_query 和 multi_queries
    """
    if not question or not question.strip():
        return QueryTransformOutput(rewritten_query="", multi_queries=[])

    import config
    from rag_graph import DashScopeChatModel
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    llm = DashScopeChatModel(
        model=config.LLM_MODEL,
        temperature=0.1,
        max_tokens=config.LLM_MAX_TOKENS,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("human", QUERY_TRANSFORM_PROMPT),
    ])

    chain = prompt | llm | StrOutputParser()
    raw_output = chain.invoke({"question": question})

    rewritten_query, multi_queries = _parse_llm_output(raw_output)

    if not rewritten_query:
        rewritten_query = question

    if len(multi_queries) < 3:
        multi_queries = _supplement_queries(rewritten_query, multi_queries)

    multi_queries = _supplement_queries(rewritten_query, multi_queries)

    return QueryTransformOutput(
        rewritten_query=rewritten_query,
        multi_queries=multi_queries,
    )


def query_transform_node(state: "GraphState") -> dict:
    """
    LangGraph 节点：Query Transform。

    Args:
        state: GraphState，包含 question 字段

    Returns:
        更新后的 state 字典，包含 rewritten_query 和 multi_queries
    """
    import time
    import sys
    start = time.time()

    question = state["question"]

    print(f"\n{'='*60}")
    print(f"[query_transform] 收到问题: {question}")
    print(f"{'='*60}")

    result = transform_query(question)
    duration_ms = int((time.time() - start) * 1000)

    print(f"\n[query_transform] ========== Query 改写结果 ==========")
    print(f"  耗时: {duration_ms}ms")
    print(f"  原始问题: {question}")
    print(f"  改写后查询: {result['rewritten_query']}")
    print(f"  多角度检索查询 ({len(result['multi_queries'])} 个):")
    for i, q in enumerate(result["multi_queries"], 1):
        print(f"    {i}. {q}")
    print(f"[query_transform] ======================================\n")

    trace_entry = {
        "node": "query_transform",
        "title": "Query 改写与扩展",
        "status": "done",
        "duration_ms": duration_ms,
        "detail": f"改写为「{result['rewritten_query'][:30]}...」，扩展为 {len(result['multi_queries'])} 个查询",
        "inputs": {"question": question},
        "outputs": {
            "rewritten_query": result["rewritten_query"],
            "multi_queries": result["multi_queries"],
        },
    }

    return {
        "rewritten_query": result["rewritten_query"],
        "multi_queries": result["multi_queries"],
        "trace": [trace_entry],
    }


if __name__ == "__main__":
    from pathlib import Path
    import sys
    _src = Path(__file__).parent.parent
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
    test_question = "老师那个卡死是什么意思啊？"
    result = transform_query(test_question)
    print(f"原始问题: {test_question}")
    print(f"改写后: {result['rewritten_query']}")
    print(f"多角度查询 ({len(result['multi_queries'])} 个):")
    for i, q in enumerate(result["multi_queries"], 1):
        print(f"  {i}. {q}")

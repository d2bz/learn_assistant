"""
RAG Graph 模块 - 检索增强生成图（LangGraph 版本）
使用图编排替换链式编排，提供完整的执行过程追踪
"""

import datetime
import json
import logging
import re
import sys
import time
from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

import config
import vector_store
import query_transform
import retrieval_rerank

logger = logging.getLogger(__name__)


_rag_graph: Any = None


# ============================
# 自定义 DashScope Chat Model
# ============================
class DashScopeChatModel(BaseChatModel):
    """基于 DashScope Generation API 的 LangChain ChatModel 封装"""

    model: str = config.LLM_MODEL
    temperature: float = config.LLM_TEMPERATURE
    max_tokens: int = config.LLM_MAX_TOKENS

    @property
    def _llm_type(self) -> str:
        return "dashscope-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        history = []
        for msg in messages[:-1]:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})

        prompt = messages[-1].content if messages else ""

        from dashscope import Generation
        resp = Generation.call(
            model=self.model,
            prompt=prompt,
            history=history,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        if resp.status_code != 200:
            raise RuntimeError(f"DashScope Generation error: {resp.message}")

        content = resp.output["text"]
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))]
        )


# ============================
# Prompt 模板
# ============================

SYSTEM_PROMPT = """你是一个专业的教材学习助手，名字叫"学习助手"。
你的职责是基于提供的【教材内容】来回答用户关于学习的问题。
请遵循以下规则：
1. 只基于【教材内容】中的信息进行回答，不要编造或添加教材之外的内容。
2. 如果【教材内容】中没有相关信息，请明确告知用户"抱歉，我在教材中没有找到相关答案"。
3. 回答要准确、简洁、有条理，可以适当引用教材原文。
4. 如果教材内容包含多个相关点，请逐一列出。
5. 保持专业、友好的语气。
6. 回复的语言应该与用户提问的语言保持一致（用户用中文提问就用中文回答）。
"""

USER_PROMPT_TEMPLATE = """【教材内容】
{context}
---
【用户问题】
{question}
---
请根据【教材内容】回答【用户问题】。"""

USER_PROMPT_TEMPLATE_WITH_REWRITE = """【改写后的问题（用于检索）】
{rewritten_query}

【教材内容】
{context}
---
【用户原始问题】
{question}
---
请根据【教材内容】回答【用户原始问题】。"""


# ============================
# LangGraph State 定义
# ============================

class GraphState(TypedDict):
    """RAG Graph 的状态结构"""
    question: str
    rewritten_query: Annotated[str, "replace"]   # LLM 改写后的学术化查询
    multi_queries: Annotated[list, "replace"]   # 多角度检索 query 列表
    book_id: str | None
    context: Annotated[str, "replace"]
    answer: Annotated[str, "replace"]
    sources: Annotated[list, "append"]
    trace: Annotated[list, "append"]
    loop_count: Annotated[int, "replace"]
    merged: Annotated[list, "replace"]           # RRF 合并后的子块列表（给 rerank_node 用）


# ============================
# 工具函数
# ============================

def _format_docs(docs: list[Document]) -> str:
    """将检索到的文档列表格式化为上下文字符串"""
    if not docs:
        return "（知识库中未找到相关内容）"

    formatted = []
    for i, doc in enumerate(docs, 1):
        chapter = doc.metadata.get("chapter", "未知章节")
        source = doc.metadata.get("source", "未知来源")
        content = doc.page_content.strip()
        formatted.append(f"【文档 {i}】（来源：{source}，章节：{chapter}）\n{content}")

    return "\n\n".join(formatted)


# ============================
# LangGraph 节点
# ============================

def retrieve_node(state: GraphState) -> dict:
    """检索节点：从向量数据库检索相关文档"""
    import sys, datetime
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    with open("debug_log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{ts}] retrieve_node 被调用: question={state['question'][:50]}\n")
    sys.stdout.write(f"[{ts}] retrieve_node 调用\n")
    sys.stdout.flush()
    start = time.time()
    question = state["question"]
    book_id = state.get("book_id") or None

    if book_id:
        results = vector_store.similarity_search_by_book(question, book_id=book_id, top_k=config.TOP_K)
        context = _format_docs([type('obj', (object,), {"page_content": d["content"], "metadata": d["metadata"]})() for d in results])
    else:
        raw_results = vector_store.similarity_search_with_score(question, top_k=config.TOP_K)
        results = [
            {
                "content": doc.page_content.strip(),
                "metadata": doc.metadata,
                "score": float(score),
            }
            for doc, score in raw_results
        ]
        context = _format_docs([doc for doc, _ in raw_results])

    duration_ms = int((time.time() - start) * 1000)

    print(f"\n[retrieve_node] ========== 检索结果摘要 ==========")
    print(f"  问题: {question}")
    print(f"  范围: {'全部教材' if not book_id else f'book_id={book_id}'}")
    print(f"  命中父块数: {len(results)}")
    print(f"  耗时: {duration_ms}ms")
    for i, r in enumerate(results, 1):
        source = r["metadata"].get("source", "未知")
        book_id_meta = r["metadata"].get("book_id", "未知")
        preview = r["content"][:150].replace("\n", " ")
        print(f"  --- 父块 {i}/{len(results)} ---")
        print(f"    source={source}, book_id={book_id_meta}, score={r.get('score', 'N/A')}")
        print(f"    内容预览: {preview}...")
    print(f"[retrieve_node] ======================================\n")

    trace_entry = {
        "node": "retrieve",
        "title": "文档检索",
        "status": "done",
        "duration_ms": duration_ms,
        "detail": f"检索到 {len(results)} 个相关文档块",
        "inputs": {"question": question, "book_id": book_id or "全部"},
        "outputs": {"doc_count": len(results), "top_scores": [round(d.get("score", 0), 3) for d in results[:3]]},
    }

    return {
        "context": context,
        "sources": results,
        "trace": [trace_entry],
    }


def generate_node(state: GraphState) -> dict:
    """生成节点：基于 RRF 重排后的检索结果生成答案"""
    start = time.time()
    question = state["question"]
    rewritten_query = state.get("rewritten_query", question)
    context = state["context"]

    llm = DashScopeChatModel(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS,
    )

    if rewritten_query and rewritten_query != question:
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_PROMPT_TEMPLATE_WITH_REWRITE),
        ])
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({
            "rewritten_query": rewritten_query,
            "context": context,
            "question": question,
        })
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_PROMPT_TEMPLATE),
        ])
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "question": question,
        })
    duration_ms = int((time.time() - start) * 1000)

    print(f"\n[generate] ========== 生成答案 ==========")
    print(f"  耗时: {duration_ms}ms")
    print(f"  答案长度: {len(answer)} 字符")
    print(f"  答案预览: {answer[:200].replace(chr(10), ' ')}...")
    print(f"[generate] ======================================\n")

    trace_entry = {
        "node": "generate",
        "title": "答案生成",
        "status": "done",
        "duration_ms": duration_ms,
        "detail": f"生成了 {len(answer)} 字符的答案",
        "inputs": {"question": question, "context_length": len(context)},
        "outputs": {"answer_length": len(answer)},
    }

    return {
        "answer": answer,
        "trace": [trace_entry],
    }


def should_loop(state: GraphState) -> str:
    """条件边：控制是否继续循环（预留扩展）"""
    return END


# ============================
# 构建 LangGraph
# ============================

def _create_rag_graph():
    """构建 RAG StateGraph（增强版：Query Transform → 双路检索 → RRF重排 → 生成）"""
    print(f"\n[rag_graph] ========== RAG Graph 配置 ==========")
    print(f"  LLM 模型: {config.LLM_MODEL}")
    print(f"  Embedding 模型: {config.EMBEDDING_MODEL}")
    print(f"  TOP_K: {config.TOP_K}")
    print(f"  BM25 启用: {config.BM25_ENABLED}")
    print(f"  BM25 索引: {config.BM25_INDEX_PATH}")
    print(f"  RRF_K: {config.RRF_K}")
    print(f"  VECTOR_SEARCH_K_MULTIPLIER: {config.VECTOR_SEARCH_K_MULTIPLIER}")
    print(f"[rag_graph] ===================================\n")

    workflow = StateGraph(GraphState)

    workflow.add_node("query_transform", query_transform.query_transform_node)
    workflow.add_node("dual_retrieve", retrieval_rerank.dual_retrieve_node)
    workflow.add_node("rerank", retrieval_rerank.rerank_node)
    workflow.add_node("generate", generate_node)

    workflow.add_edge(START, "query_transform")
    workflow.add_edge("query_transform", "dual_retrieve")
    workflow.add_edge("dual_retrieve", "rerank")
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", END)

    compiled = workflow.compile()

    logger.info(f"RAG Graph 创建成功，模型: {config.LLM_MODEL}")
    return compiled


def get_rag_graph():
    """获取 RAG Graph 单例"""
    global _rag_graph
    if _rag_graph is None:
        _rag_graph = _create_rag_graph()
    return _rag_graph


# ============================
# 主入口：回答问题
# ============================

def answer_question(question: str, book_id: str | None = None) -> dict:
    """
    使用 LangGraph 回答用户问题
    返回结果包含完整的执行 trace
    """
    import sys, datetime
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    with open("debug_log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{ts}] answer_question 调用: question={question[:50]}, book_id={book_id}\n")
    sys.stdout.write(f"[{ts}] answer_question 调用\n")
    sys.stdout.flush()

    if not question or not question.strip():
        return {
            "answer": "请输入有效的问题。",
            "sources": [],
            "question": question,
            "rewritten_query": "",
            "multi_queries": [],
            "trace": [],
            "graph_type": "langgraph",
        }

    logger.info(f"[rag_graph] 收到问题: {question}, book_id={book_id}")

    try:
        import vector_store as vs
        vs.get_vector_store()

        graph = get_rag_graph()

        logger.info("[rag_graph] 开始执行 LangGraph...")
        start_total = time.time()

        result = graph.invoke({
            "question": question,
            "rewritten_query": "",
            "multi_queries": [],
            "book_id": book_id or "",
            "context": "",
            "answer": "",
            "sources": [],
            "trace": [],
            "loop_count": 0,
            "merged": [],
        })

        total_duration_ms = int((time.time() - start_total) * 1000)

        sources = []
        for doc in result.get("sources", []):
            sources.append({
                "chapter": doc.get("metadata", {}).get("chapter", "未知"),
                "source": doc.get("metadata", {}).get("source", "未知"),
                "content": (doc.get("content", "")[:200] + "..."
                            if len(doc.get("content", "")) > 200
                            else doc.get("content", "")),
                "score": doc.get("score", 0),
            })

        full_trace = result.get("trace", [])
        full_trace.append({
            "node": "finish",
            "title": "完成",
            "status": "done",
            "duration_ms": total_duration_ms,
            "detail": "RAG 流程执行完毕",
            "inputs": {},
            "outputs": {"answer_length": len(result.get("answer", ""))},
        })

        logger.info(
            f"[rag_graph] 执行完成: answer={len(result.get('answer', ''))} chars, "
            f"steps={len(full_trace)}, total={total_duration_ms}ms"
        )

        return {
            "answer": result.get("answer", ""),
            "sources": sources,
            "question": question,
            "rewritten_query": result.get("rewritten_query", ""),
            "multi_queries": result.get("multi_queries", []),
            "trace": full_trace,
            "graph_type": "langgraph",
        }

    except Exception as e:
        logger.error(f"[rag_graph] 生成答案时出错: {e}")
        return {
            "answer": f"抱歉，发生错误：{str(e)}\n\n请检查：\n1. API Key 是否正确配置\n2. 网络连接是否正常\n3. 配置文件中的模型名称是否正确",
            "sources": [],
            "question": question,
            "rewritten_query": "",
            "multi_queries": [],
            "trace": [{
                "node": "error",
                "title": "错误",
                "status": "error",
                "duration_ms": 0,
                "detail": str(e),
                "inputs": {"question": question},
                "outputs": {},
            }],
            "graph_type": "langgraph",
        }


# ============================
# 大纲生成工作流
# ============================

OUTLINE_SYSTEM_PROMPT = """你是一位专业的课程设计师，擅长根据教材内容构建科学的课程大纲。
你的职责是分析教材内容，提取知识点，生成结构化的课程大纲。

请遵循以下规则：
1. 分析教材的整体结构和核心内容
2. 生成层次分明的大纲（章→节→知识点）
3. 每个章节需要有简洁的描述和核心知识点列表
4. 大纲格式必须严格为有效的 JSON
5. 回复中只包含 JSON，不要有其他文字"""

OUTLINE_USER_PROMPT_TEMPLATE = """请分析以下教材内容，生成课程大纲。

教材标题：{book_title}
教材内容：
---
{content}
---

请生成以下 JSON 格式的大纲（必须严格是有效 JSON，不要包含任何其他文字）：

{{
  "title": "课程名称（从教材标题推断）",
  "subject": "学科领域",
  "description": "课程的简要描述（1-2句话）",
  "chapters": [
    {{
      "id": "chapter_1",
      "title": "第一章标题",
      "description": "本章学习目标和要求（1-2句话）",
      "key_points": ["核心知识点1", "核心知识点2"],
      "sections": [
        {{
          "id": "section_1_1",
          "title": "第一节标题",
          "description": "本节内容概述",
          "key_points": ["知识点A", "知识点B"]
        }}
      ]
    }}
  ]
}}"""


def _parse_outline_json(text: str) -> dict:
    """从 LLM 输出中提取 JSON"""
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


def generate_outline(book_id: str, book_title: str, content: str) -> dict:
    """根据教材内容生成课程大纲

    Args:
        book_id: 教材ID
        book_title: 教材标题
        content: 教材全文或摘要

    Returns:
        包含大纲数据的字典
    """
    logger.info(f"[outline] 开始生成大纲: book_id={book_id}, title={book_title}")

    try:
        llm = DashScopeChatModel(
            model=config.LLM_MODEL,
            temperature=0.3,
            max_tokens=8192,
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", OUTLINE_SYSTEM_PROMPT),
            ("human", OUTLINE_USER_PROMPT_TEMPLATE),
        ])

        chain = prompt | llm | StrOutputParser()
        raw_output = chain.invoke({
            "book_title": book_title,
            "content": content[:15000],
        })

        outline = _parse_outline_json(raw_output)

        if not outline or "chapters" not in outline:
            outline = _build_fallback_outline(content, book_title)

        logger.info(f"[outline] 大纲生成完成: {len(outline.get('chapters', []))} 章节")
        return {
            "status": "success",
            "book_id": book_id,
            "outline": outline,
            "raw_output": raw_output[:500],
        }

    except Exception as e:
        logger.error(f"[outline] 大纲生成失败: {e}")
        return {
            "status": "error",
            "message": str(e),
            "outline": _build_fallback_outline(content, book_title),
        }


def _build_fallback_outline(content: str, book_title: str) -> dict:
    """当 LLM 生成失败时，构造基础大纲"""
    chapter_pattern = re.compile(
        r"^第?[零一二三四五六七八九十百千\d]+[章节条款节部分]",
        re.MULTILINE
    )
    lines = content.split("\n")
    chapters = []
    current_chapter = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if chapter_pattern.match(stripped):
            if current_chapter:
                chapters.append(current_chapter)
            current_chapter = {
                "id": f"chapter_{len(chapters)+1}",
                "title": stripped,
                "description": "",
                "key_points": [],
                "sections": [],
            }
        elif current_chapter is None:
            if not chapters:
                chapters.append({
                    "id": "chapter_1",
                    "title": book_title,
                    "description": "",
                    "key_points": [],
                    "sections": [],
                })
                current_chapter = chapters[0]

    if current_chapter and current_chapter not in chapters:
        chapters.append(current_chapter)

    return {
        "title": book_title,
        "subject": "",
        "description": "",
        "chapters": chapters if chapters else [{"id": "chapter_1", "title": book_title, "description": "", "key_points": [], "sections": []}],
    }


# ============================
# 章节内容生成工作流
# ============================

CHAPTER_CONTENT_SYSTEM_PROMPT = """你是一位专业的教学助手，负责为课程的各个章节生成详细的学习内容。

请遵循以下规则：
1. 基于章节主题和教材内容，生成全面、深入的学习内容
2. 包含：章节概述、核心概念/定义、原理说明、实例/案例
3. 使用清晰的结构和层次，便于学生理解
4. 内容要准确、专业，避免模糊表述
5. 回复语言与内容语言保持一致"""

CHAPTER_CONTENT_USER_PROMPT_TEMPLATE = """请为以下章节生成详细的学习内容。

章节：{chapter_title}
章节描述：{chapter_description}
核心知识点：{key_points}

参考教材内容：
---
{content}
---

请生成以下格式的学习内容：

# {chapter_title}

## 章节概述
[简要介绍本章的学习目标]

## 核心概念
[列出并解释本章涉及的核心概念]

## 原理与理论
[详细解释相关的原理和理论]

## 实例与应用
[提供实际的例子帮助理解]

## 重点与难点
[标注学习中的重点和难点]

## 思考与练习
[提供2-3道思考题]"""


def generate_chapter_content(
    book_id: str,
    chapter_id: str,
    chapter_title: str,
    chapter_description: str,
    key_points: list[str],
    content: str,
) -> dict:
    """生成单个章节的详细学习内容

    Args:
        book_id: 教材ID
        chapter_id: 章节ID
        chapter_title: 章节标题
        chapter_description: 章节描述
        key_points: 核心知识点列表
        content: 教材内容摘要

    Returns:
        章节学习内容
    """
    logger.info(f"[chapter] 生成章节内容: {chapter_id} - {chapter_title}")

    try:
        llm = DashScopeChatModel(
            model=config.LLM_MODEL,
            temperature=0.4,
            max_tokens=4096,
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", CHAPTER_CONTENT_SYSTEM_PROMPT),
            ("human", CHAPTER_CONTENT_USER_PROMPT_TEMPLATE),
        ])

        chain = prompt | llm | StrOutputParser()
        generated_content = chain.invoke({
            "chapter_title": chapter_title,
            "chapter_description": chapter_description,
            "key_points": ", ".join(key_points),
            "content": content[:15000],
        })

        return {
            "status": "success",
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "content": generated_content,
        }

    except Exception as e:
        logger.error(f"[chapter] 章节内容生成失败: {e}")
        return {
            "status": "error",
            "message": str(e),
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "content": f"章节内容生成失败: {e}",
        }


# ============================
# 测试生成工作流
# ============================

QUIZ_SYSTEM_PROMPT = """你是一位专业的出题专家，负责根据教材内容生成高质量的测试题目。

请遵循以下规则：
1. 生成的题目必须完全基于教材内容，不能超出教材范围
2. 题目要有一定的区分度，涵盖不同的知识点
3. 选项要有迷惑性，但不能有明显错误
4. 每道题目必须附带正确答案和详细解析
5. 回复格式必须严格为有效的 JSON 数组，不要有其他文字"""

QUIZ_USER_PROMPT_TEMPLATE = """请根据以下教材内容，生成 {count} 道高质量选择题。

教材内容：
---
{content}
---

请生成以下 JSON 格式的题目列表（严格有效 JSON，数组，不要有任何其他文字）：

[
  {{
    "number": 1,
    "question": "题目内容",
    "options": [
      {{"label": "A", "text": "选项A内容"}},
      {{"label": "B", "text": "选项B内容"}},
      {{"label": "C", "text": "选项C内容"}},
      {{"label": "D", "text": "选项D内容"}}
    ],
    "answer": "A",
    "explanation": "正确答案解析"
  }}
]"""


def _parse_quiz_json(text: str) -> list[dict]:
    """从 LLM 输出中提取题目列表 JSON"""
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    return []


def generate_quiz(
    book_id: str,
    content: str,
    count: int = 10,
    chapter_ids: list[str] | None = None,
) -> dict:
    """根据教材内容生成测试题

    Args:
        book_id: 教材ID
        content: 教材内容
        count: 题目数量
        chapter_ids: 指定章节范围（可选）

    Returns:
        包含测试题的字典
    """
    logger.info(f"[quiz] 生成测试题: book_id={book_id}, count={count}")

    try:
        llm = DashScopeChatModel(
            model=config.LLM_MODEL,
            temperature=0.5,
            max_tokens=8192,
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", QUIZ_SYSTEM_PROMPT),
            ("human", QUIZ_USER_PROMPT_TEMPLATE),
        ])

        chain = prompt | llm | StrOutputParser()
        raw_output = chain.invoke({
            "count": count,
            "content": content[:20000],
        })

        questions = _parse_quiz_json(raw_output)

        if len(questions) < count:
            logger.warning(f"[quiz] 仅生成了 {len(questions)} 道题目（期望 {count}）")

        return {
            "status": "success",
            "book_id": book_id,
            "count": len(questions),
            "questions": questions,
            "raw_output": raw_output[:500],
        }

    except Exception as e:
        logger.error(f"[quiz] 测试题生成失败: {e}")
        return {
            "status": "error",
            "message": str(e),
            "questions": [],
        }


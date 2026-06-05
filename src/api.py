"""
FastAPI 服务层 - 教材学习助手
基于 LangChain + 阿里云 DashScope 的 RAG 系统

启动方式:
    cd d:/zhuo mian/shits/work/five
    python src/main.py          # Web 模式（默认）
    uvicorn src.api:app --reload --port 8000
"""

import datetime
import logging
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

# 确保 src/ 目录在 sys.path 中，使得相对导入可用
_src_dir = Path(__file__).parent.resolve()
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import config
from dotenv import load_dotenv

# 加载 .env 环境变量
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path, override=True)

# 从环境变量覆盖 config（确保 .env 优先级最高）
def _apply_env_overrides():
    if os.getenv("DASHSCOPE_API_KEY"):
        config.API_KEY = os.getenv("DASHSCOPE_API_KEY")
    if os.getenv("BASE_URL"):
        config.BASE_URL = os.getenv("BASE_URL")
    if os.getenv("EMBEDDING_MODEL"):
        config.EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
    if os.getenv("LLM_MODEL"):
        config.LLM_MODEL = os.getenv("LLM_MODEL")
    if os.getenv("LLM_TEMPERATURE"):
        config.LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE"))
    if os.getenv("LLM_MAX_TOKENS"):
        config.LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS"))
    if os.getenv("CHROMA_PERSIST_DIR"):
        config.CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR")
    if os.getenv("TOP_K"):
        config.TOP_K = int(os.getenv("TOP_K"))
    if os.getenv("SIMILARITY_THRESHOLD"):
        config.SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD"))

_apply_env_overrides()

logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ============================
# 生命周期管理
# ============================

_kb_ready = False
_kb_error: Optional[str] = None


@asynccontextmanager
async def lifespan(app: Any):
    global _kb_ready, _kb_error
    import sys
    sys.stdout.write("[启动] 应用启动中...\n")
    sys.stdout.flush()
    with open("debug_log.txt", "w", encoding="utf-8") as f:
        f.write(f"[启动] 服务重启 {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    import vector_store

    try:
        count = vector_store.get_collection_count()
        if count == 0:
            raise RuntimeError("向量库为空，请先上传并处理教材。")
        import rag_graph
        rag_graph.get_rag_graph()
        _kb_ready = True
        logger.info(f"知识库加载成功，共 {count} 个文档块")

        docstore_has_data = vector_store._check_docstore_dir()
        if docstore_has_data:
            print(f"[启动] ★ 检索策略: 父子块策略 (docstore 已就绪, collection={config.CHROMA_CHILDREN_COLLECTION})")
        else:
            print(f"[启动] ! 检索策略: 传统检索 (docstore 为空，将回退到 collection=knowledge_base)")
    except Exception as e:
        _kb_ready = False
        _kb_error = str(e)
        logger.warning(f"知识库加载失败: {e}（服务仍可启动，用户提问时将报错）")

    yield

    logger.info("应用关闭中...")


# ============================
# 数据模型
# ============================

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: Optional[str] = Field(None, description="会话 ID，用于关联对话历史")
    book_id: Optional[str] = Field(None, description="指定教材ID，在指定教材范围内问答")


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    question: str
    session_id: str
    sources_count: int
    trace: list[dict] = Field(default_factory=list)
    graph_type: str = "langgraph"


# ============================
# 对话历史存储（内存中，进程重启会丢失）
# ============================

_chat_sessions: dict[str, list[dict]] = {}


def _get_or_create_session(session_id: Optional[str]) -> str:
    if session_id and session_id in _chat_sessions:
        return session_id
    new_id = session_id or str(uuid.uuid4())
    _chat_sessions[new_id] = []
    return new_id


# ============================
# 应用实例
# ============================

app = FastAPI(
    title="教材学习助手",
    description="基于 LangChain + 阿里云 DashScope 的 RAG 智能学习助手，支持教材上传、大纲生成、知识问答和测试生成。",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件
if Path("web").exists():
    app.mount("/web", StaticFiles(directory="web"), name="web")



# ============================
# 路由
# ============================

@app.get("/", response_class=FileResponse)
async def serve_index():
    return FileResponse("web/index.html", media_type="text/html")


@app.get("/api/test")
async def test_endpoint():
    """极简测试端点，用于验证请求是否到达 Python"""
    import sys, datetime
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] /api/test 被调用\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    try:
        with open("debug_log.txt", "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        sys.stdout.write(f"[{ts}] 文件写入失败: {e}\n")
        sys.stdout.flush()
    return {"ok": True, "ts": ts, "cwd": os.getcwd()}


@app.get("/api/health")
async def health_check():
    import textbook_manager
    books = textbook_manager.list_textbooks()
    vector_count = _get_vector_count()
    return {
        "status": "ok" if _kb_ready else "degraded",
        "kb_ready": _kb_ready,
        "kb_error": _kb_error,
        "vector_count": vector_count,
        "textbook_count": len(books),
        "textbooks": [
            {
                "id": b.get("id"),
                "title": b.get("title"),
                "status": b.get("status"),
                "vectorized": b.get("vectorized", False),
                "outline_generated": b.get("outline_generated", False),
                "quiz_generated": b.get("quiz_generated", False),
            }
            for b in books
        ],
    }


def _get_vector_count() -> int:
    try:
        import vector_store
        return vector_store.get_collection_count()
    except Exception:
        return 0


def _reload_kb():
    """重载向量库（清除缓存后重新加载）"""
    global _kb_ready, _kb_error
    import vector_store
    import rag_graph
    vector_store._vector_store = None
    rag_graph._rag_graph = None
    try:
        count = vector_store.get_collection_count()
        if count == 0:
            raise RuntimeError("向量库为空，请先上传并处理教材。")
        _kb_ready = True
        _kb_error = None
        return True
    except Exception as e:
        _kb_ready = False
        _kb_error = str(e)
        return False


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    import sys as _sys
    import datetime as _dt
    _ts = _dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    try:
        _line = f"[{_ts}] ==== /api/chat 入口 ====\n"
        _sys.stdout.write(_line)
        _sys.stdout.flush()
        with open("debug_log.txt", "a", encoding="utf-8") as _f:
            _f.write(_line)
    except Exception as e:
        _sys.stdout.write(f"[{_ts}] 调试代码异常: {e}\n")
        _sys.stdout.flush()

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    if not _kb_ready:
        raise HTTPException(
            status_code=503,
            detail=f"知识库未就绪：{_kb_error or '未知错误'}。请先上传并处理教材。"
        )

    session_id = _get_or_create_session(request.session_id)

    try:
        import rag_graph

        result = rag_graph.answer_question(
            request.question,
            book_id=request.book_id,
        )
        answer = result["answer"]
        sources = result.get("sources", [])
        trace = result.get("trace", [])

        _chat_sessions[session_id].append({
            "role": "user",
            "content": request.question,
        })
        _chat_sessions[session_id].append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "trace": trace,
        })

        return ChatResponse(
            answer=answer,
            sources=sources,
            question=request.question,
            session_id=session_id,
            sources_count=len(sources),
            trace=trace,
            graph_type="langgraph",
        )

    except Exception as e:
        logger.exception("问答处理出错")
        _sys.stdout.write(f"[{_ts}] !!! /api/chat 异常: {e}\n")
        _sys.stdout.flush()
        try:
            with open("debug_log.txt", "a", encoding="utf-8") as _f:
                _f.write(f"[{_ts}] !!! /api/chat 异常: {e}\n")
        except:
            pass
        raise HTTPException(status_code=500, detail=f"生成答案时出错：{str(e)}")


@app.get("/api/chat/history")
async def get_chat_history(session_id: str):
    if session_id not in _chat_sessions:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "session_id": session_id,
        "history": _chat_sessions[session_id],
    }


@app.delete("/api/chat/history")
async def clear_chat_history(session_id: str):
    if session_id not in _chat_sessions:
        raise HTTPException(status_code=404, detail="会话不存在")
    _chat_sessions[session_id] = []
    return {"message": "对话历史已清空", "session_id": session_id}


# ============================
# 教材管理 API
# ============================

class UploadResponse(BaseModel):
    book_id: str
    filename: str
    title: str
    message: str


@app.post("/api/upload", response_model=UploadResponse)
async def upload_textbook(file: UploadFile):
    """上传教材文件（txt）"""
    import textbook_manager

    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="仅支持 .txt 文件")

    root = Path(__file__).parent.parent.resolve()
    upload_dir = root / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    file_path = upload_dir / safe_filename

    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    title = file.filename.replace(".txt", "").strip()
    book = textbook_manager.register_textbook(
        filename=file.filename,
        title=title,
        file_size=len(content),
        file_path=str(file_path),
    )

    logger.info(f"教材上传成功: {file.filename} -> book_id={book['id']}")
    return UploadResponse(
        book_id=book["id"],
        filename=file.filename,
        title=title,
        message="教材上传成功",
    )


@app.post("/api/textbooks/{book_id}/process")
async def process_textbook(book_id: str):
    """处理教材：使用父子块分割策略分词 + 向量化入库"""
    global _kb_ready, _kb_error
    import textbook_manager
    import vector_store as vs
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    book = textbook_manager.get_textbook(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="教材不存在")

    file_path = Path(book["file_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="教材文件不存在")

    raw_content = file_path.read_text(encoding="utf-8")
    content = raw_content.strip()

    lines = content.split("\n")
    if lines and lines[0].strip() and not lines[0].strip().startswith("#"):
        title_line = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        content = f"{title_line}\n\n{body}"

    doc = Document(
        page_content=content,
        metadata={
            "source": str(file_path.name),
            "file_path": str(file_path),
            "book_id": book_id,
            "book_title": book["title"],
        }
    )

    import parent_child_retriever
    result = parent_child_retriever.ingest_documents_with_retriever(
        [doc],
        parent_chunk_size=config.MAX_PARENT_CHARS,
        child_chunk_size=config.CHUNK_SIZE,
        child_overlap=config.CHUNK_OVERLAP,
    )

    textbook_manager.update_textbook(
        book_id,
        status="processed",
        chunk_count=result.get("doc_count", 0),
        vectorized=True,
    )

    vs._vector_store = None

    try:
        count = vector_store.get_collection_count()
        if count > 0:
            _kb_ready = True
            _kb_error = None
    except Exception:
        pass

    return {
        "message": "教材处理完成（父子块策略）",
        "book_id": book_id,
        "doc_count": result.get("doc_count", 0),
    }


@app.get("/api/textbooks")
async def list_textbooks():
    """列出所有教材"""
    import textbook_manager
    return {"textbooks": textbook_manager.list_textbooks()}


@app.get("/api/textbooks/{book_id}")
async def get_textbook(book_id: str):
    """获取教材详情"""
    import textbook_manager
    book = textbook_manager.get_textbook(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="教材不存在")
    return book


@app.delete("/api/textbooks/{book_id}")
async def delete_textbook(book_id: str):
    """删除教材及其所有相关数据"""
    import outline_store
    import parent_child_retriever
    import textbook_manager

    book = textbook_manager.get_textbook(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="教材不存在")

    file_path = Path(book["file_path"])
    if file_path.exists():
        file_path.unlink()

    parent_child_retriever.delete_by_book_id(book_id)
    outline_store.delete_outline(book_id)
    textbook_manager.delete_textbook(book_id)

    try:
        from bm25_index import BM25Indexer
        indexer = BM25Indexer()
        indexer.load()
        original_size = indexer.size
        indexer.corpus = [
            c for c in indexer.corpus
            if c.metadata.get("book_id") != book_id
        ]
        texts = [c.tokenized_text for c in indexer.corpus if c.tokenized_text]
        if texts:
            from rank_bm25 import BM25Okapi
            indexer._bm25 = BM25Okapi(texts)
        else:
            indexer._bm25 = None
        indexer.save()
        logger.info(f"BM25 索引已更新，删除了 {original_size - indexer.size} 个 chunks")
    except Exception as e:
        logger.warning(f"BM25 索引更新失败（不影响教材删除）：{e}")

    import vector_store as vs
    vs._vector_store = None

    return {"message": "教材已删除", "book_id": book_id}


# ============================
# 大纲 API
# ============================

@app.post("/api/outline/generate/{book_id}")
async def generate_outline(book_id: str):
    """根据教材内容生成课程大纲"""
    import outline_store
    import rag_graph
    import textbook_manager
    import vector_store as vs

    book = textbook_manager.get_textbook(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="教材不存在")

    if not book.get("vectorized"):
        raise HTTPException(status_code=400, detail="教材尚未向量化入库，请先处理教材")

    vs.get_vector_store()

    docs = vs.similarity_search_by_book(
        "请提取本章节目录、章节标题、学习目标",
        book_id=book_id,
        top_k=20,
    )
    content = "\n\n".join([d["content"] for d in docs])

    if not content.strip():
        raise HTTPException(status_code=400, detail="无法从向量库中检索到足够的教材内容")

    result = rag_graph.generate_outline(book_id, book["title"], content)
    outline_data = result.get("outline", {})

    outline_store.create_outline(book_id, book["title"], outline_data)
    textbook_manager.update_textbook(book_id, outline_generated=True)

    return {
        "message": "大纲生成完成",
        "book_id": book_id,
        "outline": outline_data,
        "chapter_count": len(outline_data.get("chapters", [])),
    }


@app.get("/api/outline/{book_id}")
async def get_outline(book_id: str):
    """获取教材的大纲"""
    import outline_store
    outline = outline_store.get_outline(book_id)
    if not outline:
        raise HTTPException(status_code=404, detail="大纲不存在，请先生成")
    return outline


@app.get("/api/outlines")
async def list_outlines():
    """列出所有已生成的大纲"""
    import outline_store
    return {"outlines": outline_store.list_outlines()}


# ============================
# 章节内容 API
# ============================

@app.get("/api/chapter/{book_id}/{chapter_id}")
async def get_chapter_content(book_id: str, chapter_id: str):
    """获取章节学习内容"""
    import outline_store
    import rag_graph
    import vector_store as vs

    outline = outline_store.get_outline(book_id)
    if not outline:
        raise HTTPException(status_code=404, detail="大纲不存在")

    chapter = None
    for ch in outline.get("chapters", []):
        if ch.get("id") == chapter_id:
            chapter = ch
            break

    if not chapter:
        raise HTTPException(status_code=404, detail="章节不存在")

    if "generated_content" in chapter:
        return {
            "chapter_id": chapter_id,
            "chapter_title": chapter["title"],
            "content": chapter["generated_content"],
            "cached": True,
        }

    vs.get_vector_store()

    key_points = chapter.get("key_points", [])
    query_text = chapter["title"] + " " + chapter.get("description", "")
    if key_points:
        query_text += " " + " ".join(key_points[:5])

    docs = vs.similarity_search_by_book(query_text, book_id=book_id, top_k=10)
    content = "\n\n".join([d["content"] for d in docs])

    result = rag_graph.generate_chapter_content(
        book_id=book_id,
        chapter_id=chapter_id,
        chapter_title=chapter["title"],
        chapter_description=chapter.get("description", ""),
        key_points=key_points,
        content=content,
    )

    outline_store.update_chapter_content(
        book_id, chapter_id, result.get("content", "")
    )

    return {
        "chapter_id": chapter_id,
        "chapter_title": chapter["title"],
        "content": result.get("content", ""),
        "cached": False,
    }


# ============================
# 测试生成 API
# ============================

class QuizRequest(BaseModel):
    count: int = Field(default=10, ge=5, le=50)
    chapter_ids: Optional[list[str]] = Field(default=None, description="指定章节范围")


@app.post("/api/quiz/generate/{book_id}")
async def generate_quiz(book_id: str, request: QuizRequest):
    """生成测试题"""
    import rag_graph
    import textbook_manager
    import vector_store as vs

    book = textbook_manager.get_textbook(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="教材不存在")

    if not book.get("vectorized"):
        raise HTTPException(status_code=400, detail="教材尚未向量化入库")

    vs.get_vector_store()

    docs = vs.similarity_search_by_book(
        "请提取所有知识点、概念、定义、原理、规则",
        book_id=book_id,
        top_k=20,
    )
    content = "\n\n".join([d["content"] for d in docs])

    if not content.strip():
        raise HTTPException(status_code=400, detail="无法从向量库中检索到足够的教材内容")

    result = rag_graph.generate_quiz(
        book_id=book_id,
        content=content,
        count=request.count,
        chapter_ids=request.chapter_ids,
    )

    textbook_manager.update_textbook(book_id, quiz_generated=True)

    return {
        "message": "测试题生成完成",
        "book_id": book_id,
        "count": result.get("count", 0),
        "questions": result.get("questions", []),
    }


class GradeRequest(BaseModel):
    submissions: list[dict]
    book_id: Optional[str] = None
    book_title: Optional[str] = None


@app.post("/api/quiz/grade")
async def grade_quiz(request: GradeRequest):
    """批改测试题

    submissions 格式: [{"question": "题目内容", "answer": "A", "correct_answer": "A"}, ...]
    """
    submissions = request.submissions
    book_id = request.book_id
    book_title = request.book_title
    total = len(submissions)
    correct = sum(1 for s in submissions if s.get("answer", "").upper() == s.get("correct_answer", "").upper())
    score = round(correct / total * 100, 1) if total > 0 else 0

    details = []
    wrong_entries = []
    for i, s in enumerate(submissions):
        user_ans = s.get("answer", "").upper()
        correct_ans = s.get("correct_answer", "").upper()
        is_correct = user_ans == correct_ans
        detail = {
            "index": i + 1,
            "question": s.get("question", ""),
            "options": s.get("options", []),
            "user_answer": s.get("answer", ""),
            "correct_answer": correct_ans,
            "is_correct": is_correct,
            "explanation": s.get("explanation", ""),
        }
        details.append(detail)
        if not is_correct:
            wrong_entries.append(detail)

    return {
        "total": total,
        "correct": correct,
        "score": score,
        "passed": score >= 60,
        "details": details,
        "wrong_entries": wrong_entries,
        "book_id": book_id or "",
        "book_title": book_title or "",
    }


# ============================
# 错题本 API
# ============================

class WrongAnswerAddRequest(BaseModel):
    question: str
    options: list[dict]
    correct_answer: str
    user_answer: str
    explanation: str
    book_id: str
    book_title: str
    chapter_id: Optional[str] = None
    chapter_title: Optional[str] = None


@app.get("/api/wrong-answers")
async def list_wrong_answers(
    book_id: Optional[str] = None,
    chapter_id: Optional[str] = None,
    reviewed: Optional[bool] = None,
):
    """获取错题列表，支持按教材/章节/复习状态过滤"""
    import wrong_answer_store

    entries = wrong_answer_store.list_entries(
        book_id=book_id,
        chapter_id=chapter_id,
        reviewed=reviewed,
    )
    stats = wrong_answer_store.get_stats()
    return {
        "entries": entries,
        "total": len(entries),
        "stats": stats,
    }


@app.get("/api/wrong-answers/grouped")
async def get_wrong_answers_grouped():
    """按教材和章节分组获取错题"""
    import wrong_answer_store

    grouped = wrong_answer_store.get_entries_grouped_by_book()
    stats = wrong_answer_store.get_stats()
    return {
        "grouped": grouped,
        "stats": stats,
    }


@app.post("/api/wrong-answers")
async def add_wrong_answer(request: WrongAnswerAddRequest):
    """添加一条错题记录"""
    import wrong_answer_store

    entry = wrong_answer_store.add_entry(
        question=request.question,
        options=request.options,
        correct_answer=request.correct_answer,
        user_answer=request.user_answer,
        explanation=request.explanation,
        book_id=request.book_id,
        book_title=request.book_title,
        chapter_id=request.chapter_id,
        chapter_title=request.chapter_title,
    )
    stats = wrong_answer_store.get_stats()
    return {"entry": entry, "stats": stats}


@app.post("/api/wrong-answers/{entry_id}/review")
async def review_wrong_answer(entry_id: str, reviewed: bool = True):
    """标记/取消标记错题为已复习"""
    import wrong_answer_store

    if reviewed:
        ok = wrong_answer_store.mark_reviewed(entry_id)
    else:
        ok = wrong_answer_store.mark_unreviewed(entry_id)
    if ok:
        entry = wrong_answer_store.get_entry(entry_id)
        return {"entry": entry}
    raise HTTPException(status_code=404, detail="错题记录不存在")


@app.delete("/api/wrong-answers/{entry_id}")
async def delete_wrong_answer(entry_id: str):
    """删除一条错题"""
    import wrong_answer_store

    ok = wrong_answer_store.delete_entry(entry_id)
    if ok:
        return {"message": "删除成功"}
    raise HTTPException(status_code=404, detail="错题记录不存在")


@app.delete("/api/wrong-answers/book/{book_id}")
async def delete_wrong_answers_by_book(book_id: str):
    """删除某教材下的所有错题"""
    import wrong_answer_store

    deleted = wrong_answer_store.delete_entries_by_book(book_id)
    return {"message": f"已删除 {deleted} 条错题", "deleted": deleted}


@app.get("/api/wrong-answers/stats")
async def get_wrong_answer_stats():
    """获取错题本统计"""
    import wrong_answer_store

    stats = wrong_answer_store.get_stats()
    return stats


# ============================
# 启动入口（可通过 python main.py 直接运行）
# ============================

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api:app", host=host, port=port, reload=True)

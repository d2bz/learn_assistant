"""
向量检索模块 - 运行时检索
从已持久化的 Chroma 向量数据库中检索相关内容。
不负责向量化入库，入库请使用 ingest.py。
"""

import logging
import os
from typing import List, Optional

import config

logger = logging.getLogger(__name__)

_vector_store: Optional["Chroma"] = None


def _get_vector_store() -> "Chroma":
    """获取（或初始化）向量数据库"""
    global _vector_store

    if _vector_store is not None:
        return _vector_store

    from langchain_chroma import Chroma
    from langchain_community.embeddings import DashScopeEmbeddings

    persist_dir = config.CHROMA_PERSIST_DIR

    if not os.path.exists(persist_dir):
        raise RuntimeError(
            f"向量数据库未初始化。请先上传并处理教材，"
            f"或使用 ingest.py 工具入库：\n"
            f"  python ingest.py --document docs/"
        )

    embeddings_fn = DashScopeEmbeddings(
        model=config.EMBEDDING_MODEL,
        dashscope_api_key=config.API_KEY,
    )

    _vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings_fn,
        collection_name="knowledge_base",
    )

    return _vector_store


def get_vector_store():
    """获取向量数据库（公开接口）"""
    return _get_vector_store()


def get_collection_count() -> int:
    """获取向量数据库中的文档数量"""
    try:
        return _get_vector_store()._collection.count()
    except Exception:
        return 0


def similarity_search_with_score(query: str, top_k: int = None) -> List[tuple]:
    """执行相似度检索，返回 (Document, score) 元组列表"""
    if top_k is None:
        top_k = config.TOP_K

    vector_store = _get_vector_store()
    results = vector_store.similarity_search_with_score(query, k=top_k)

    filtered = [
        (doc, score)
        for doc, score in results
        if score >= config.SIMILARITY_THRESHOLD
    ]
    return filtered


def similarity_search_by_book(
    query: str,
    book_id: str,
    top_k: int = None,
) -> List[dict]:
    """在指定教材范围内执行相似度检索

    Args:
        query: 检索查询
        book_id: 教材ID
        top_k: 返回数量

    Returns:
        文档字典列表
    """
    if top_k is None:
        top_k = config.TOP_K

    vector_store = _get_vector_store()

    try:
        results = vector_store.similarity_search_with_score(
            query,
            k=top_k * 3,
            filter={"book_id": book_id},
        )
    except Exception:
        results = []

    docs = []
    for doc, score in results:
        if score >= config.SIMILARITY_THRESHOLD:
            docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
            })

    return docs[:top_k]

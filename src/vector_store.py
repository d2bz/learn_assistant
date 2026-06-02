"""
向量检索模块 - 运行时检索

支持两种检索策略：
1. 父子块检索（ParentDocumentRetriever）：检索时返回父文档完整上下文
   - 子块存 Chroma collection=knowledge_base_children
   - 父块存 LocalFileStore (data/docstore/)
2. 传统直接检索（兼容旧数据）：直接查 Chroma collection=knowledge_base
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

import config

logger = logging.getLogger(__name__)

_vector_store: Optional["Chroma"] = None


def _get_embedding_fn():
    """获取 Embedding 函数"""
    from langchain_community.embeddings import DashScopeEmbeddings
    return DashScopeEmbeddings(
        model=config.EMBEDDING_MODEL,
        dashscope_api_key=config.API_KEY,
    )


def _check_chroma_dir() -> bool:
    """检查 Chroma 目录是否存在"""
    return os.path.exists(config.CHROMA_PERSIST_DIR)


def _check_docstore_dir() -> bool:
    """检查 docstore 目录是否存在"""
    from pathlib import Path
    root = Path(__file__).parent.parent.resolve()
    docstore = root / config.DOCSTORE_DIR
    return docstore.exists() and any(docstore.iterdir())


# ============================
# 父子块检索（新策略）
# ============================

def get_parent_child_retriever():
    """
    获取语义感知父子块检索器（运行时，每次请求构建新实例）
    """
    from .parent_child_retriever import SemanticParentChildRetriever
    return SemanticParentChildRetriever(
        collection_name=config.CHROMA_CHILDREN_COLLECTION,
        max_parent_tokens=config.MAX_PARENT_TOKENS,
        max_child_tokens=config.MAX_CHILD_TOKENS,
    )


def parent_child_similarity_search(query: str, top_k: int | None = None) -> List[dict]:
    """
    使用父子块策略执行相似度检索，返回父文档列表

    流程: Chroma 匹配子块 → 获取 doc_id → LocalFileStore 取父文档完整内容
    """
    from langchain_core.documents import Document
    from langchain_chroma import Chroma
    from langchain_classic.storage import LocalFileStore, create_kv_docstore

    if top_k is None:
        top_k = config.TOP_K

    if not _check_chroma_dir():
        raise RuntimeError(
            f"向量数据库未初始化。请先上传并处理教材，"
            f"或使用 ingest_v2.py 工具入库：\n"
            f"  python src/ingest_v2.py --file docs/"
        )

    try:
        embedding = _get_embedding_fn()
        vectorstore = Chroma(
            persist_directory=config.CHROMA_PERSIST_DIR,
            embedding_function=embedding,
            collection_name=config.CHROMA_CHILDREN_COLLECTION,
        )
        raw_results = vectorstore.similarity_search_with_score(query, k=top_k * 3)
    except Exception as e:
        logger.warning(f"Chroma 检索失败: {e}")
        return []

    if not raw_results:
        print(f"[父子检索] query='{query}', 未匹配到任何子块")
        return []

    print(f"[父子检索] query='{query}', Chroma 返回 {len(raw_results)} 个子块候选，开始去重合并...")

    seen_ids = set()
    parent_ids = []
    child_match_summary = []
    for doc, score in raw_results:
        pid = doc.metadata.get("doc_id")
        if pid and pid not in seen_ids:
            parent_ids.append(pid)
            seen_ids.add(pid)
            child_match_summary.append({
                "child_id": doc.id,
                "parent_id": pid,
                "score": float(score),
                "source": doc.metadata.get("source", "未知"),
                "preview": doc.page_content[:80].replace("\n", " "),
            })
        if len(parent_ids) >= top_k:
            break

    print(
        f"[父子检索] 子块匹配: 共 {len(raw_results)} 个子块候选，"
        f"去重后 {len(parent_ids)} 个父块ID，匹配详情:"
    )
    for i, m in enumerate(child_match_summary, 1):
        print(
            f"  子块 {i}: child_id={m['child_id']}, parent_id={m['parent_id']}, "
            f"score={m['score']:.3f}, source={m['source']}, "
            f"preview='{m['preview']}...'"
        )

    if not parent_ids:
        print("[父子检索] 未提取到有效 parent_id，返回空结果")
        return []

    root = Path(__file__).parent.parent.resolve()
    docstore_path = root / config.DOCSTORE_DIR
    fs = LocalFileStore(root_path=str(docstore_path))
    docstore = create_kv_docstore(fs)

    fetched = docstore.mget(parent_ids)

    results = []
    for doc in fetched:
        if doc is not None:
            page_content = doc.page_content.strip() if hasattr(doc, 'page_content') else str(doc)
            metadata = doc.metadata if hasattr(doc, 'metadata') else {}
            results.append({
                "content": page_content,
                "metadata": metadata,
                "score": 1.0,
            })

    print(
        f"[父子检索] 父块获取: 请求 {len(parent_ids)} 个父块ID，"
        f"从 docstore 成功获取 {len(results)} 个父块"
    )
    for i, r in enumerate(results, 1):
        source = r["metadata"].get("source", "未知")
        book_id = r["metadata"].get("book_id", "未知")
        preview = r["content"][:100].replace("\n", " ")
        print(f"  父块 {i}: source={source}, book_id={book_id}, content='{preview}...'")

    return results


def parent_child_similarity_search_by_book(
    query: str,
    book_id: str,
    top_k: int | None = None,
) -> List[dict]:
    """
    在指定教材范围内使用父子块策略检索
    """
    if top_k is None:
        top_k = config.TOP_K

    if not _check_chroma_dir():
        raise RuntimeError(
            f"向量数据库未初始化。请先上传并处理教材。"
        )

    from langchain_chroma import Chroma

    embedding = _get_embedding_fn()
    vectorstore = Chroma(
        persist_directory=config.CHROMA_PERSIST_DIR,
        embedding_function=embedding,
        collection_name=config.CHROMA_CHILDREN_COLLECTION,
    )

    try:
        raw_results = vectorstore.similarity_search_with_score(
            query,
            k=top_k * 3,
            filter={"book_id": book_id},
        )
    except Exception:
        raw_results = []

    filtered = [
        (doc, score)
        for doc, score in raw_results
        if score >= config.SIMILARITY_THRESHOLD
    ]

    print(
        f"[父子检索-by_book] query='{query}', book_id={book_id}, "
        f"Chroma 返回 {len(raw_results)} 个子块候选，"
        f"阈值过滤后 {len(filtered)} 个"
    )

    if not filtered:
        return []

    child_docs = [doc for doc, _ in filtered[:top_k]]

    from .parent_child_retriever import build_parent_child_retriever
    from langchain_classic.storage import LocalFileStore, create_kv_docstore
    from pathlib import Path

    root = Path(__file__).parent.parent.resolve()
    docstore_path = root / config.DOCSTORE_DIR
    fs = LocalFileStore(root_path=str(docstore_path))
    docstore = create_kv_docstore(fs)

    parent_docs = []
    seen_ids = set()
    parent_ids_to_fetch = []
    child_match_summary = []
    for child_doc in child_docs:
        parent_id = child_doc.metadata.get("doc_id")
        if parent_id and parent_id not in seen_ids:
            parent_ids_to_fetch.append(parent_id)
            seen_ids.add(parent_id)
            child_match_summary.append({
                "child_id": child_doc.id,
                "parent_id": parent_id,
                "score": float(score) if (score := next((s for d, s in raw_results if d.id == child_doc.id), 1.0)) else 1.0,
                "preview": child_doc.page_content[:80].replace("\n", " "),
            })

    print(
        f"[父子检索-by_book] 子块匹配: 共 {len(child_docs)} 个子块，"
        f"去重后 {len(parent_ids_to_fetch)} 个父块ID，匹配详情:"
    )
    for i, m in enumerate(child_match_summary, 1):
        print(
            f"  子块 {i}: child_id={m['child_id']}, parent_id={m['parent_id']}, "
            f"score={m['score']:.3f}, preview='{m['preview']}...'"
        )

    if parent_ids_to_fetch:
        fetched = docstore.mget(parent_ids_to_fetch)
        for doc in fetched:
            if doc is not None:
                parent_docs.append(doc)

    if not parent_docs:
        parent_docs = [
            type("Doc", (), {"page_content": d.page_content, "metadata": d.metadata})()
            for d in child_docs
        ]

    results = []
    for doc in parent_docs:
        results.append({
            "content": doc.page_content.strip(),
            "metadata": doc.metadata,
            "score": 1.0,
        })

    print(
        f"[父子检索-by_book] 父块获取: 请求 {len(parent_ids_to_fetch)} 个父块ID，"
        f"从 docstore 成功获取 {len(results)} 个父块"
    )
    for i, r in enumerate(results, 1):
        source = r["metadata"].get("source", "未知")
        preview = r["content"][:100].replace("\n", " ")
        print(f"  父块 {i}: source={source}, content='{preview}...'")

    return results[:top_k]


# ============================
# 传统直接检索（兼容旧数据 collection=knowledge_base）
# ============================

def _get_vector_store() -> "Chroma":
    """获取（或初始化）向量数据库"""
    global _vector_store

    if _vector_store is not None:
        return _vector_store

    from langchain_chroma import Chroma

    if not _check_chroma_dir():
        raise RuntimeError(
            f"向量数据库未初始化。请先上传并处理教材，"
            f"或使用 ingest_v2.py 工具入库：\n"
            f"  python src/ingest_v2.py --file docs/"
        )

    embeddings_fn = _get_embedding_fn()

    _vector_store = Chroma(
        persist_directory=config.CHROMA_PERSIST_DIR,
        embedding_function=embeddings_fn,
        collection_name="knowledge_base",
    )

    return _vector_store


def get_vector_store():
    """获取向量数据库（公开接口）"""
    return _get_vector_store()


def get_collection_count() -> int:
    """获取向量数据库中的文档数量（优先统计新 collection）"""
    try:
        from langchain_chroma import Chroma
        embedding = _get_embedding_fn()

        vs_children = Chroma(
            persist_directory=config.CHROMA_PERSIST_DIR,
            embedding_function=embedding,
            collection_name=config.CHROMA_CHILDREN_COLLECTION,
        )
        count = vs_children._collection.count()
        if count > 0:
            return count
    except Exception:
        pass

    try:
        return _get_vector_store()._collection.count()
    except Exception:
        return 0


def legacy_similarity_search_with_score(query: str, top_k: int = None) -> List[tuple]:
    """执行传统相似度检索（兼容旧数据 collection=knowledge_base）"""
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


def similarity_search_with_score(query: str, top_k: int = None) -> List[tuple]:
    """执行相似度检索，优先使用父子块策略"""
    import sys, datetime
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    with open("debug_log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{ts}] similarity_search_with_score: query={query[:30]}\n")
    sys.stdout.write(f"[{ts}] similarity_search_with_score 调用\n")
    sys.stdout.flush()
    if top_k is None:
        top_k = config.TOP_K

    if _check_docstore_dir():
        try:
            docs = parent_child_similarity_search(query, top_k)
            if docs:
                from langchain_core.documents import Document
                return [
                    (Document(page_content=d["content"], metadata=d["metadata"]), d["score"])
                    for d in docs
                ]
            print("[检索] 父子块检索返回空，回退到传统检索")
        except Exception as e:
            print(f"[检索] 父子块检索异常，回退到传统检索: {e}")
    else:
        print("[检索] docstore 为空，回退到传统检索 (collection=knowledge_base)")

    return legacy_similarity_search_with_score(query, top_k)


def similarity_search_by_book(
    query: str,
    book_id: str,
    top_k: int = None,
) -> List[dict]:
    """在指定教材范围内执行相似度检索，优先使用父子块策略"""
    if top_k is None:
        top_k = config.TOP_K

    if _check_docstore_dir():
        try:
            docs = parent_child_similarity_search_by_book(query, book_id, top_k)
            if docs:
                return docs
            print("[检索-by_book] 父子块检索返回空，回退到传统检索")
        except Exception as e:
            print(f"[检索-by_book] 父子块检索异常，回退到传统检索: {e}")
    else:
        print("[检索-by_book] docstore 为空，回退到传统检索 (collection=knowledge_base)")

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

"""
文本向量化模块 - 文档块 Embedding 生成与持久化存储
由 ingest.py 单独调用，不参与运行时检索。
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import List, Optional

import config

logger = logging.getLogger(__name__)

# ============================
# 哈希校验
# ============================


def compute_content_hash(chunks: List[dict]) -> str:
    """对 chunk 内容计算 MD5 哈希"""
    content_str = json.dumps(
        [c.get("content", "") for c in chunks],
        ensure_ascii=False,
    )
    return hashlib.md5(content_str.encode("utf-8")).hexdigest()


def _meta_path(persist_dir: str) -> str:
    return os.path.join(persist_dir, ".meta.json")


def load_meta(persist_dir: str) -> dict:
    """从 .meta.json 加载元数据"""
    path = _meta_path(persist_dir)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_meta(persist_dir: str, chunks_hash: str, count: int):
    """保存向量库元数据到 .meta.json"""
    path = _meta_path(persist_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"chunks_hash": chunks_hash, "count": count}, f)


# ============================
# 向量化入库核心
# ============================


def _clean_metadata(meta: dict) -> dict:
    """清理 metadata，过滤 Chroma 不支持的类型"""
    cleaned = {}
    for k, v in meta.items():
        if v is None:
            cleaned[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        else:
            cleaned[k] = str(v)
    return cleaned


def _build_docs_and_ids(chunks: List[dict]) -> tuple:
    """将 chunks 列表转换为 LangChain Document 列表和唯一 ID 列表"""
    from langchain_core.documents import Document

    docs = []
    ids = []
    for c in chunks:
        source = c.get("metadata", {}).get("source", "unknown")
        chunk_idx = c.get("metadata", {}).get("chunk_index", 0)
        book_id = c.get("metadata", {}).get("book_id", "")
        safe_id = f"{book_id}_{source}_{chunk_idx}" if book_id else f"{source}_{chunk_idx}"
        meta = _clean_metadata(c.get("metadata", {}))
        docs.append(Document(page_content=c["content"], metadata=meta))
        ids.append(safe_id)
    return docs, ids


def _build_safe_id(source: str, chunk_index: int, book_id: str = "") -> str:
    """构建安全的文档ID"""
    safe_src = source.replace("/", "_").replace("\\", "_").replace(":", "_")
    if book_id:
        return f"{book_id}_{safe_src}_{chunk_index}"
    return f"{safe_src}_{chunk_index}"


def ingest(
    chunks: List[dict],
    persist_dir: Optional[str] = None,
    force_rebuild: bool = False,
) -> dict:
    """将文档块批量向量化并持久化到 Chroma

    Args:
        chunks: 文档块列表，每项包含 content 和 metadata
        persist_dir: Chroma 持久化目录，默认使用 config.CHROMA_PERSIST_DIR
        force_rebuild: 是否强制重建（清空旧数据后重新向量化）

    Returns:
        包含入库统计信息的字典
    """
    from langchain_chroma import Chroma
    from langchain_community.embeddings import DashScopeEmbeddings

    persist_dir = persist_dir or config.CHROMA_PERSIST_DIR
    collection_name = "knowledge_base"

    embeddings = DashScopeEmbeddings(
        model=config.EMBEDDING_MODEL,
        dashscope_api_key=config.API_KEY,
    )

    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    docs, ids = _build_docs_and_ids(chunks)
    total = len(docs)

    existing_count = 0
    is_up_to_date = False

    if not force_rebuild and os.path.exists(persist_dir):
        try:
            existing = Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings,
                collection_name=collection_name,
            )
            existing_count = existing._collection.count()
            existing_ids = set(existing._collection.get()["ids"])

            missing_ids = set(ids) - existing_ids
            if not missing_ids and total == existing_count:
                logger.info("向量数据库已是最新，无需更新")
                is_up_to_date = True
            elif not missing_ids and total > existing_count:
                # 数量不一致但 ID 完全包含，可能是历史重建遗留，按 force_rebuild 处理
                logger.warning(
                    f"向量库记录数 ({existing_count}) 与 chunks 数量 ({total}) 不一致，"
                    "强制重建..."
                )
                force_rebuild = True
            else:
                logger.info(
                    f"向量库已有 {existing_count} 条，新增 {len(missing_ids)} 条..."
                )
        except Exception as e:
            logger.warning(f"加载已有向量库失败，将重建: {e}")
            force_rebuild = True

    if is_up_to_date:
        return {
            "status": "up_to_date",
            "total_chunks": total,
            "vector_count": existing_count,
            "new_vectors": 0,
            "persist_dir": persist_dir,
        }

    if force_rebuild:
        logger.info("强制重建向量数据库，清空旧数据...")
        import shutil
        shutil.rmtree(persist_dir, ignore_errors=True)
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        existing_count = 0

    logger.info(f"正在调用 DashScope API 向量化 {total} 个文档块...")
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        ids=ids,
    )

    chunks_hash = compute_content_hash(chunks)
    save_meta(persist_dir, chunks_hash, total)

    final_count = vector_store._collection.count()
    logger.info(
        f"向量化入库完成！共 {final_count} 条记录，"
        f"持久化至 {persist_dir}"
    )

    return {
        "status": "success",
        "total_chunks": total,
        "vector_count": final_count,
        "new_vectors": final_count - existing_count,
        "persist_dir": persist_dir,
        "chunks_hash": chunks_hash,
    }


# ============================
# 教材专用向量操作
# ============================


def _get_embeddings():
    """获取 DashScope Embeddings 实例"""
    from langchain_community.embeddings import DashScopeEmbeddings
    return DashScopeEmbeddings(
        model=config.EMBEDDING_MODEL,
        dashscope_api_key=config.API_KEY,
    )


def get_embedding_function():
    """获取 DashScope Embeddings 实例（公开接口）"""
    return _get_embeddings()


def ingest_textbook(
    chunks: List[dict],
    book_id: str,
    force_rebuild: bool = False,
) -> dict:
    """将单本教材的文档块向量化入库

    所有 chunk 都带有相同的 book_id metadata，
    通过 Chroma 的 filter 功能实现按教材隔离检索。

    Args:
        chunks: 教材的文档块列表
        book_id: 教材唯一标识
        force_rebuild: 是否强制重建该教材的向量

    Returns:
        入库统计信息
    """
    from langchain_chroma import Chroma
    import shutil

    persist_dir = config.CHROMA_PERSIST_DIR
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = _get_embeddings()

    valid_chunks = [c for c in chunks if c.get("content", "").strip()]
    total = len(valid_chunks)

    if total == 0:
        return {
            "status": "empty",
            "total_chunks": 0,
            "vector_count": 0,
            "new_vectors": 0,
        }

    if force_rebuild:
        _delete_textbook_vectors(book_id, persist_dir, embeddings)

    docs, ids = _build_docs_and_ids(valid_chunks)
    safe_ids = [_build_safe_id(
        valid_chunks[i].get("metadata", {}).get("source", "unknown"),
        valid_chunks[i].get("metadata", {}).get("chunk_index", i),
        book_id,
    ) for i in range(len(valid_chunks))]

    try:
        vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name="knowledge_base",
        )

        existing_ids = set(vector_store._collection.get()["ids"])
        safe_ids_set = set(safe_ids)
        missing_ids = safe_ids_set - existing_ids

        if not missing_ids:
            logger.info(f"教材 {book_id} 向量库已是最新，无需更新")
            return {
                "status": "up_to_date",
                "total_chunks": total,
                "vector_count": vector_store._collection.count(),
                "new_vectors": 0,
            }

        missing_docs = [docs[safe_ids.index(m)] for m in missing_ids if m in safe_ids]
        missing_safe_ids = [m for m in missing_ids if m in safe_ids]

        vector_store.add_documents(documents=missing_docs, ids=missing_safe_ids)
        logger.info(f"教材 {book_id} 新增 {len(missing_docs)} 条向量记录")

    except Exception:
        vector_store = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_name="knowledge_base",
            ids=safe_ids,
        )

    final_count = vector_store._collection.count()
    return {
        "status": "success",
        "total_chunks": total,
        "vector_count": final_count,
        "new_vectors": len([i for i in safe_ids if i not in (existing_ids if "existing_ids" in dir() else [])]),
        "persist_dir": persist_dir,
    }


def _delete_textbook_vectors(book_id: str, persist_dir: str, embeddings):
    """删除指定教材的所有向量记录"""
    from langchain_chroma import Chroma

    try:
        vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name="knowledge_base",
        )
        all_data = vector_store._collection.get()
        ids_to_delete = [
            vid for vid, meta in zip(all_data["ids"], all_data["metadatas"])
            if meta.get("book_id") == book_id
        ]
        if ids_to_delete:
            vector_store._collection.delete(ids=ids_to_delete)
            logger.info(f"已删除教材 {book_id} 的 {len(ids_to_delete)} 条向量记录")
    except Exception as e:
        logger.warning(f"删除教材向量时出错: {e}")


def delete_textbook_vectors(book_id: str) -> dict:
    """删除指定教材的所有向量记录（公开接口）"""
    embeddings = _get_embeddings()
    persist_dir = config.CHROMA_PERSIST_DIR

    try:
        _delete_textbook_vectors(book_id, persist_dir, embeddings)
        return {"status": "success", "book_id": book_id}
    except Exception as e:
        return {"status": "error", "message": str(e)}

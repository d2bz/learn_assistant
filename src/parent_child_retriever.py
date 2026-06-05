"""
父子块检索器模块 - 语义感知分块策略

架构原则：
  - 父块（Parent）：用于 LLM 生成，严格按语义边界切，1000 token 上限
  - 子块（Child）：用于向量检索，从完整句子组合，不超过 200 token

切分标准：
  - 父块：标题 > 段落 > 句子，1000 token 是上限不是目标，宁小不凑、宁超不硬断
  - 子块：从完整父块拆成所有完整句子，再组合成 ≤200 token 的块
  - 极端：父块 < 子块上限时，父块 = 子块，不拆分
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Iterator

import config
import embeddings

logger = logging.getLogger(__name__)


def _sanitize_key(key: str) -> str:
    """将 key 转换为 LocalFileStore 安全的纯 ASCII 字符。"""
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", key)
    return hashlib.sha1(safe.encode("utf-8")).hexdigest()[:32] + "_" + safe[:64]


# ─── 句子级分句器 ────────────────────────────────────────────────────────────

def _split_into_sentences(text: str) -> list[str]:
    """将文本拆分为完整句子列表（不切断句子）。"""
    # 中文句子结束符：。！？.
    # 英文句子结束符：. ! ?
    # 排除省略号和缩写场景
    pattern = r'(?<=[。！？.!?])\s*'
    parts = re.split(pattern, text.strip())
    return [p.strip() for p in parts if p.strip()]


def _is_heading_line(text: str) -> bool:
    """判断一行是否为标题/小标题（按 Markdown # 或行首无句末标点判断）。"""
    t = text.strip()
    if t.startswith("#"):
        return True
    if re.match(r'^第[一二三四五六七八九十百千零\d]+[章节篇部分]', t):
        return True
    if re.match(r'^\d+[.、]\s+\S', t) and len(t) < 60:
        return True
    if re.match(r'^[\u4e00-\u9fff]{1,20}$', t) and len(t) < 30 and not any(c in t for c in '。！？'):
        return True
    return False


def _paragraphs_from_text(text: str) -> list[dict]:
    """将原始文本按段落和标题拆分为语义单元列表。

    Returns:
        list[{"type": "heading"|"paragraph", "text": str, "line_start": int}]
    """
    lines = text.split('\n')
    units = []
    current_para_lines = []
    line_start = 1

    for i, line in enumerate(lines):
        i0 = i + 1
        stripped = line.strip()
        if not stripped:
            if current_para_lines:
                units.append({
                    "type": "paragraph",
                    "text": "\n".join(current_para_lines),
                    "line_start": line_start,
                })
                current_para_lines = []
                line_start = i0 + 1
            continue

        if _is_heading_line(stripped):
            if current_para_lines:
                units.append({
                    "type": "paragraph",
                    "text": "\n".join(current_para_lines),
                    "line_start": line_start,
                })
                current_para_lines = []
            units.append({"type": "heading", "text": stripped, "line_start": i0})
            line_start = i0 + 1
        else:
            if not current_para_lines:
                line_start = i0
            current_para_lines.append(stripped)

    if current_para_lines:
        units.append({
            "type": "paragraph",
            "text": "\n".join(current_para_lines),
            "line_start": line_start,
        })

    return units


def _estimate_tokens(text: str) -> int:
    """粗估 token 数：中文按字数，英文按空格分词。"""
    # 中文字符视为 1 token，英文单词约 1.3 token
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    non_chinese = len(text) - chinese_chars
    return chinese_chars + int(non_chinese / 4)


# ─── 父块构建 ────────────────────────────────────────────────────────────────

def _build_parent_chunks(
    text: str,
    max_parent_tokens: int = 1000,
) -> list[str]:
    """按语义边界构建父块（用于 LLM 生成）。

    规则：
    - 以标题和段落为天然边界
    - 1000 token 是硬上限，宁超不硬断
    - 跨块重叠：前一块末尾 1-2 个完整句子附加到下一块开头
    - 短内容单独成块
    - 超大段落：先拆句子，再按句子组合
    """
    if not text.strip():
        return []

    units = _paragraphs_from_text(text)
    parents: list[str] = []
    current_tokens = 0
    current_lines: list[str] = []
    overlap_sentences: list[str] = []  # 跨块重叠的完整句子

    for unit in units:
        content = unit["text"]

        if unit["type"] == "heading":
            heading_tokens = _estimate_tokens(content)
            if current_lines and current_tokens + heading_tokens > max_parent_tokens:
                parents.append("\n".join(current_lines))
                overlap_sentences = _take_tail_sentences(parents[-1], 2)
                current_lines = []
                current_tokens = 0

            current_lines.append(content)
            current_tokens += heading_tokens
            continue

        # 段落：按句子拆分后再组合
        sentences = _split_into_sentences(content)
        if not sentences:
            continue

        for sent in sentences:
            sent_tokens = _estimate_tokens(sent)

            # 如果单个句子就超过上限，保持完整（超长单句兜底）
            if sent_tokens > max_parent_tokens:
                if current_lines:
                    parents.append("\n".join(current_lines))
                    overlap_sentences = _take_tail_sentences(parents[-1], 2)
                    current_lines = []
                    current_tokens = 0
                parents.append(sent)
                overlap_sentences = _take_tail_sentences(sent, 2)
                current_tokens = 0
                continue

            # 尝试追加
            if current_tokens + sent_tokens <= max_parent_tokens:
                current_lines.append(sent)
                current_tokens += sent_tokens
            else:
                # 触发换块：先追加重叠句子，再追加当前句
                if overlap_sentences:
                    for ov in overlap_sentences:
                        ov_tokens = _estimate_tokens(ov)
                        if current_tokens + ov_tokens <= max_parent_tokens:
                            current_lines.append(ov)
                            current_tokens += ov_tokens
                    overlap_sentences = []

                parents.append("\n".join(current_lines))
                overlap_sentences = _take_tail_sentences(parents[-1], 2)
                current_lines = [sent]
                current_tokens = sent_tokens

    if current_lines:
        parents.append("\n".join(current_lines))

    return [p for p in parents if p.strip()]


def _take_tail_sentences(text: str, n: int = 2) -> list[str]:
    """取文本末尾 n 个完整句子（用于跨块重叠）。"""
    sents = _split_into_sentences(text)
    return sents[-n:] if len(sents) > n else sents


# ─── 子块构建 ────────────────────────────────────────────────────────────────

def _build_child_chunks(
    parent_text: str,
    max_child_tokens: int = 200,
) -> list[str]:
    """从完整父块构建子块（用于向量检索）。

    规则：
    - 先拆成所有完整句子
    - 再组合成不超过 max_child_tokens 的块
    - 父块 < max_child_tokens 时，父块 = 子块，不拆分
    - 子块永远由完整句子组成，不会切断句子
    """
    parent_tokens = _estimate_tokens(parent_text)

    # 极端情况：父块比子块上限还短，直接返回父块
    if parent_tokens <= max_child_tokens:
        return [parent_text.strip()]

    sentences = _split_into_sentences(parent_text)
    if not sentences:
        return [parent_text.strip()]

    # 只有一个句子但超长：保持完整（超长单句兜底）
    if len(sentences) == 1:
        return [parent_text.strip()]

    children: list[str] = []
    current_sentences: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = _estimate_tokens(sent)

        if current_tokens + sent_tokens <= max_child_tokens:
            current_sentences.append(sent)
            current_tokens += sent_tokens
        else:
            if current_sentences:
                children.append("".join(current_sentences))
            current_sentences = [sent]
            current_tokens = sent_tokens

    if current_sentences:
        children.append("".join(current_sentences))

    return children


# ─── LangChain Document 兼容结构 ────────────────────────────────────────────

def _make_langchain_doc(content: str, metadata: dict) -> "Document":
    from langchain_core.documents import Document
    return Document(page_content=content, metadata=metadata)


# ─── 核心检索器 ──────────────────────────────────────────────────────────────

class SemanticParentChildRetriever:
    """语义感知父子块检索器。

    入库流程：
      原始文档 → 父块（语义边界，≤1000 token）→ 子块（完整句子组合，≤200 token）
                → 父块存入 docstore，子块存入 Chroma

    检索流程：
      查询 → Chroma 匹配子块 → 提取 parent_id → docstore 取完整父块 → 返回
    """

    def __init__(
        self,
        collection_name: str | None = None,
        max_parent_tokens: int | None = None,
        max_child_tokens: int | None = None,
    ):
        from langchain_chroma import Chroma
        from langchain_classic.storage import LocalFileStore, create_kv_docstore

        self.collection_name = collection_name or config.CHROMA_CHILDREN_COLLECTION
        self.max_parent_tokens = max_parent_tokens or config.MAX_PARENT_TOKENS
        self.max_child_tokens = max_child_tokens or config.MAX_CHILD_TOKENS

        self.embedding = embeddings.get_embedding_function()
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

        docstore_path = _get_docstore_dir()
        self.fs = LocalFileStore(root_path=docstore_path)
        self.docstore = create_kv_docstore(self.fs)

        self._child_id_to_parent_id: dict[str, str] = {}

    def _generate_ids(self, prefix: str, n: int) -> list[str]:
        import uuid
        return [f"{prefix}_{uuid.uuid4().hex[:8]}" for _ in range(n)]

    def add_documents(self, documents: list, ids=None) -> list[dict]:
        """将文档入库，自动完成父子块分割，并构建 BM25 索引。

        Returns:
            list[dict]: 入库 chunk 列表，供 BM25 索引使用。
            每个 dict 包含 {"id": str, "text": str, "metadata": dict}
        """
        from langchain_core.documents import Document

        all_child_docs: list[Document] = []
        all_child_ids: list[str] = []
        all_parent_ids: list[str] = []
        total_parents = 0
        all_chunks: list[dict] = []  # 用于 BM25 索引

        for doc in documents:
            if hasattr(doc, "page_content"):
                content = doc.page_content
                meta = dict(doc.metadata) if hasattr(doc, "metadata") else {}
            else:
                content = str(doc.get("content", ""))
                meta = dict(doc.get("metadata", {}))

            book_id = meta.get("book_id", "unknown")
            source = meta.get("source", "unknown")
            prefix = _sanitize_key(f"{book_id}_{source.replace('/', '_')}")

            parents = _build_parent_chunks(content, self.max_parent_tokens)
            total_parents += len(parents)
            for i, parent_text in enumerate(parents):
                parent_id = f"{prefix}_parent_{i}_{id(parent_text) % 100000:05d}"

                self.docstore.mset([(parent_id, Document(page_content=parent_text, metadata=meta))])

                children = _build_child_chunks(parent_text, self.max_child_tokens)
                for j, child_text in enumerate(children):
                    child_id = f"{prefix}_child_{i}_{j}_{id(child_text) % 100000:05d}"
                    child_meta = {**meta, "doc_id": parent_id}
                    all_child_docs.append(_make_langchain_doc(child_text, child_meta))
                    all_child_ids.append(child_id)
                    self._child_id_to_parent_id[child_id] = parent_id
                    all_parent_ids.append(parent_id)
                    all_chunks.append({
                        "id": child_id,
                        "text": child_text,
                        "metadata": {**child_meta, "doc_id": parent_id},
                    })

        if all_child_docs:
            self.vectorstore.add_documents(all_child_docs, ids=all_child_ids)
            logger.info(
                f"入库完成：{total_parents} 个父块，{len(all_child_docs)} 个子块"
                f"（max_parent={self.max_parent_tokens} tokens, max_child={self.max_child_tokens} tokens）"
            )

        return all_chunks

    def similarity_search(self, query: str, top_k: int = 5) -> list:
        """向量检索：Chroma 匹配子块 → 返回完整父块（去重）。"""
        child_results = self.vectorstore.similarity_search(query, k=top_k * 3)
        seen: set[str] = set()
        parents: list = []

        for child_doc in child_results:
            child_id = child_doc.id
            parent_id = self._child_id_to_parent_id.get(child_id)
            if not parent_id or parent_id in seen:
                continue
            seen.add(parent_id)

            parent_text = self.docstore.mget([parent_id])[0]
            if parent_text:
                from langchain_core.documents import Document
                text = parent_text.page_content if hasattr(parent_text, "page_content") else str(parent_text)
                parents.append(Document(
                    page_content=text,
                    metadata={**child_doc.metadata, "parent_id": parent_id},
                ))
            if len(parents) >= top_k:
                break

        return parents

    def invoke(self, query: str, search_kwargs: dict | None = None) -> list:
        """LangChain Runnable 接口。"""
        k = (search_kwargs or {}).get("k", 5)
        return self.similarity_search(query, top_k=k)


def _get_docstore_dir() -> str:
    root = Path(__file__).parent.parent.resolve()
    docstore_path = root / config.DOCSTORE_DIR
    docstore_path.mkdir(parents=True, exist_ok=True)
    return str(docstore_path)


# ─── 兼容旧接口的工厂函数 ────────────────────────────────────────────────────

def build_parent_child_retriever(
    collection_name: str | None = None,
    parent_chunk_size: int | None = None,
    child_chunk_size: int | None = None,
    child_overlap: int | None = None,
) -> "SemanticParentChildRetriever":
    """
    构建语义感知父子块检索器（替代旧版 ParentDocumentRetriever）。

    Args:
        collection_name: Chroma collection 名称
        parent_chunk_size: 父块目标大小（字符数，保留兼容性，内部转为 token）
        child_chunk_size: 子块大小（字符数，保留兼容性）
        child_overlap: 子块重叠（已废弃，语义切分自带句子级重叠）

    Returns:
        SemanticParentChildRetriever 实例
    """
    max_parent = parent_chunk_size or config.MAX_PARENT_CHARS
    max_child = child_chunk_size or config.CHUNK_SIZE

    return SemanticParentChildRetriever(
        collection_name=collection_name,
        max_parent_tokens=max_parent,
        max_child_tokens=max_child,
    )


# ─── 旧接口兼容（供其他模块直接调用） ────────────────────────────────────────

def ingest_documents_with_retriever(
    documents: list,
    collection_name: str | None = None,
    parent_chunk_size: int | None = None,
    child_chunk_size: int | None = None,
    child_overlap: int | None = None,
) -> dict:
    """使用语义感知检索器将文档入库，并同步构建 BM25 索引。"""
    from langchain_core.documents import Document

    retriever = build_parent_child_retriever(
        collection_name=collection_name,
        parent_chunk_size=parent_chunk_size,
        child_chunk_size=child_chunk_size,
        child_overlap=child_overlap,
    )

    langchain_docs = []
    for doc in documents:
        if hasattr(doc, "page_content"):
            langchain_docs.append(Document(
                page_content=doc.page_content,
                metadata=doc.metadata if hasattr(doc, "metadata") else {},
            ))
        else:
            langchain_docs.append(doc)

    all_chunks = retriever.add_documents(langchain_docs, ids=None)

    if all_chunks:
        _update_bm25_index(all_chunks)

    return {
        "status": "success",
        "doc_count": len(langchain_docs),
        "chunk_count": len(all_chunks),
    }


def _update_bm25_index(new_chunks: list[dict]) -> None:
    """将新 chunks 增量添加到 BM25 索引"""
    try:
        from bm25_index import BM25Indexer
        indexer = BM25Indexer()
        indexer.load()
        indexer.add_chunks(new_chunks)
        indexer.save()
        logger.info(f"BM25 索引已更新：+{len(new_chunks)} 个 chunks")
    except Exception as e:
        logger.warning(f"BM25 索引更新失败（不影响向量入库）：{e}")


def delete_by_book_id(book_id: str, collection_name: str | None = None) -> dict:
    """删除指定教材的所有父文档和子块记录。"""
    from langchain_chroma import Chroma
    from langchain_classic.storage import LocalFileStore, create_kv_docstore

    collection_name = collection_name or config.CHROMA_CHILDREN_COLLECTION
    docstore_path = _get_docstore_dir()

    child_deleted = 0
    parent_deleted = 0

    try:
        embedding = embeddings.get_embedding_function()
        vs = Chroma(
            persist_directory=config.CHROMA_PERSIST_DIR,
            embedding_function=embedding,
            collection_name=collection_name,
        )
        all_data = vs._collection.get()
        child_ids_to_delete = [
            vid for vid, meta in zip(all_data["ids"], all_data["metadatas"])
            if meta.get("book_id") == book_id
        ]
        if child_ids_to_delete:
            vs._collection.delete(ids=child_ids_to_delete)
            child_deleted = len(child_ids_to_delete)
            logger.info(f"已删除 {child_deleted} 个子块向量记录")
    except Exception as e:
        logger.warning(f"删除子块向量时出错: {e}")

    try:
        parent_id_key = "doc_id"
        parent_ids_to_delete = set()
        if child_deleted > 0 and "metadatas" in all_data:
            parent_ids_to_delete = set(
                meta.get(parent_id_key)
                for meta in all_data["metadatas"]
                if meta.get("book_id") == book_id and meta.get(parent_id_key)
            )

        fs = LocalFileStore(root_path=docstore_path)
        docstore = create_kv_docstore(fs)

        if parent_ids_to_delete:
            for pid in parent_ids_to_delete:
                docstore.delete(pid)
                parent_deleted += 1
            logger.info(f"已删除 {parent_deleted} 个父文档")
        else:
            fs2 = LocalFileStore(root_path=docstore_path)
            all_keys = list(fs2.yield_keys())
            sanitized_book = _sanitize_key(book_id)
            for key in all_keys:
                if key.startswith(sanitized_book) or key.endswith(f"_{book_id}_") or f"_{book_id}_" in key:
                    fs2.delete(key)
                    parent_deleted += 1
            if parent_deleted > 0:
                logger.info(f"已删除 {parent_deleted} 个父文档")
    except Exception as e:
        logger.warning(f"删除父文档时出错: {e}")

    return {
        "status": "success",
        "child_deleted": child_deleted,
        "parent_deleted": parent_deleted,
    }

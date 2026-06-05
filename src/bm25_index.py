"""
BM25 索引模块 - 关键词检索

支持：
1. 从 chunk 列表构建 BM25 索引
2. 增量添加 chunks 到现有索引
3. 持久化索引到 JSON 文件
4. 执行 BM25 检索

BM25 索引与 Chroma 向量库共用同一份 chunk 元数据：
- 入库时同步构建（ingest_v2.py）
- 检索时按 book_id 过滤
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """检索结果数据结构（供 retrieval_rerank 使用）"""
    chunk_id: str
    content: str
    metadata: dict
    score: float
    rank: int
    source: str = "bm25"


@dataclass
class BM25Chunk:
    """BM25 索引中的 chunk 条目"""
    id: str
    text: str
    tokenized_text: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class BM25Indexer:
    """
    BM25 索引构建器，支持增量更新和持久化。

    持久化格式：data/bm25_index.json
    索引内容：(chunk_id, chunk_text, tokenized_text, metadata)
    """

    def __init__(self, index_path: str | None = None):
        self.index_path = Path(index_path or config.BM25_INDEX_PATH)
        self.corpus: list[BM25Chunk] = []
        self._bm25: Optional["BM25Okapi"] = None

    def _get_bm25_impl(self):
        """延迟导入 rank_bm25，避免未安装时报错"""
        try:
            from rank_bm25 import BM25Okapi
            return BM25Okapi
        except ImportError:
            raise RuntimeError(
                "rank_bm25 未安装，请运行：\n"
                "  D:\\zhuo mian\\shits\\work\\learn_assistant\\.venv\\Scripts\\pip install rank_bm25"
            )

    def _tokenize(self, text: str) -> list[str]:
        """中文分词（使用 jieba）"""
        try:
            import jieba
            return list(jieba.cut(text))
        except ImportError:
            raise RuntimeError(
                "jieba 未安装，请运行：\n"
                "  D:\\zhuo mian\\shits\\work\\learn_assistant\\.venv\\Scripts\\pip install jieba"
            )

    def build_from_chunks(self, chunks: list[dict]) -> None:
        """
        从 chunk 列表构建全新的 BM25 索引。

        Args:
            chunks: list[dict]，每个 dict 包含 id, text, metadata 字段
        """
        BM25Okapi = self._get_bm25_impl()

        self.corpus = []
        texts: list[list[str]] = []

        for c in chunks:
            chunk_id = c.get("id", "")
            text = c.get("text", "")
            metadata = c.get("metadata", {})
            tokenized = self._tokenize(text)

            self.corpus.append(BM25Chunk(
                id=chunk_id,
                text=text,
                tokenized_text=tokenized,
                metadata=metadata,
            ))
            texts.append(tokenized)

        self._bm25 = BM25Okapi(texts)
        logger.info(f"BM25 索引构建完成：{len(self.corpus)} 个 chunks")

    def add_chunks(self, chunks: list[dict]) -> None:
        """
        增量添加 chunks 到现有索引。

        Args:
            chunks: list[dict]，新增的 chunk 列表
        """
        if not chunks:
            return

        BM25Okapi = self._get_bm25_impl()

        texts: list[list[str]] = []
        for c in chunks:
            chunk_id = c.get("id", "")
            text = c.get("text", "")
            metadata = c.get("metadata", {})
            tokenized = self._tokenize(text)

            self.corpus.append(BM25Chunk(
                id=chunk_id,
                text=text,
                tokenized_text=tokenized,
                metadata=metadata,
            ))
            texts.append(tokenized)

        all_texts = [chunk.tokenized_text for chunk in self.corpus]
        self._bm25 = BM25Okapi(all_texts)
        logger.info(f"BM25 索引增量更新完成：+{len(chunks)} 个 chunks，总计 {len(self.corpus)} 个")

    def search(
        self,
        query: str,
        top_k: int = 5,
        book_id: str | None = None,
    ) -> list[RetrievalResult]:
        """
        执行 BM25 检索。

        Args:
            query: 检索查询
            top_k: 返回结果数量上限
            book_id: 按教材 ID 过滤（可选）

        Returns:
            list[RetrievalResult]，按 BM25 分数降序排列
        """
        if self._bm25 is None:
            print(f"  [BM25] 索引未初始化，尝试加载...")
            logger.warning("BM25 索引未初始化，尝试加载...")
            self.load()
            if self._bm25 is None:
                print(f"  [BM25] 索引为空，返回空结果")
                return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        results: list[RetrievalResult] = []
        seen_ids: set[str] = set()

        for rank, (idx, score) in enumerate(indexed_scores):
            if score <= 0:
                break

            item = self.corpus[idx]

            if book_id and item.metadata.get("book_id") != book_id:
                continue

            if item.id in seen_ids:
                continue
            seen_ids.add(item.id)

            results.append(RetrievalResult(
                chunk_id=item.id,
                content=item.text,
                metadata=item.metadata,
                score=float(score),
                rank=rank,
                source="bm25",
            ))

            if len(results) >= top_k:
                break

        return results

    def save(self) -> None:
        """
        持久化索引元数据到 JSON 文件。
        注意：BM25Okapi 对象不可序列化，仅保存 corpus。
        """
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        serializable_corpus = [
            {
                "id": c.id,
                "text": c.text,
                "tokenized_text": c.tokenized_text,
                "metadata": c.metadata,
            }
            for c in self.corpus
        ]

        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(serializable_corpus, f, ensure_ascii=False, indent=2)

        logger.info(f"BM25 索引已保存到 {self.index_path}（{len(self.corpus)} 个 chunks）")

    def load(self) -> None:
        """从 JSON 文件加载索引，并重建 BM25 对象"""
        if not self.index_path.exists():
            logger.info(f"BM25 索引文件不存在：{self.index_path}，将从头构建")
            return

        try:
            with open(self.index_path, encoding="utf-8") as f:
                serializable_corpus = json.load(f)

            BM25Okapi = self._get_bm25_impl()

            self.corpus = [
                BM25Chunk(
                    id=c["id"],
                    text=c["text"],
                    tokenized_text=c.get("tokenized_text", []),
                    metadata=c.get("metadata", {}),
                )
                for c in serializable_corpus
            ]

            texts = [c.tokenized_text for c in self.corpus if c.tokenized_text]
            if texts:
                self._bm25 = BM25Okapi(texts)

            logger.info(f"BM25 索引加载完成：{len(self.corpus)} 个 chunks")
        except Exception as e:
            logger.warning(f"BM25 索引加载失败：{e}，索引为空")
            self.corpus = []
            self._bm25 = None

    @property
    def size(self) -> int:
        """返回索引中 chunk 总数"""
        return len(self.corpus)

    def clear(self) -> None:
        """清空索引"""
        self.corpus = []
        self._bm25 = None


# ============================
# 便捷函数
# ============================

_global_indexer: BM25Indexer | None = None


def get_bm25_indexer() -> BM25Indexer:
    """获取全局 BM25Indexer 单例"""
    global _global_indexer
    if _global_indexer is None:
        _global_indexer = BM25Indexer()
        _global_indexer.load()
        if _global_indexer.size == 0:
            print(f"  [BM25] 索引为空（data/bm25_index.json 不存在或为空），将跳过 BM25 检索")
    return _global_indexer


def bm25_search(
    queries: list[str],
    book_id: str | None = None,
    top_k: int = 5,
) -> list[RetrievalResult]:
    """
    对多个 query 执行 BM25 检索，合并结果。

    Args:
        queries: 多角度查询列表
        book_id: 按教材 ID 过滤（可选）
        top_k: 每个 query 返回的结果数量

    Returns:
        所有 query 结果合并后的 list[RetrievalResult]
    """
    indexer = get_bm25_indexer()
    all_results: list[RetrievalResult] = []

    for q in queries:
        results = indexer.search(q, top_k=top_k, book_id=book_id)
        all_results.extend(results)

    return all_results


def rebuild_bm25_index(chunks: list[dict]) -> None:
    """
    从 chunk 列表重建 BM25 索引（清空旧数据后重新构建）。

    Args:
        chunks: list[dict]，包含 id, text, metadata
    """
    indexer = BM25Indexer()
    indexer.build_from_chunks(chunks)
    indexer.save()
    global _global_indexer
    _global_indexer = indexer


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    test_chunks = [
        {
            "id": "chunk_001",
            "text": "计算机网络是计算机技术与通信技术结合的产物，用于实现资源共享和信息交换。",
            "metadata": {"book_id": "test", "content": "计算机网络是计算机技术与通信技术结合的产物，用于实现资源共享和信息交换。"},
        },
        {
            "id": "chunk_002",
            "text": "网络协议是网络中计算机或设备之间进行通信时所使用的规则集合。",
            "metadata": {"book_id": "test", "content": "网络协议是网络中计算机或设备之间进行通信时所使用的规则集合。"},
        },
        {
            "id": "chunk_003",
            "text": "OSI参考模型将网络协议分为七层，从下到上分别是物理层、数据链路层、网络层、传输层、会话层、表示层和应用层。",
            "metadata": {"book_id": "test", "content": "OSI参考模型将网络协议分为七层。"},
        },
    ]

    indexer = BM25Indexer(index_path="data/test_bm25_index.json")
    indexer.build_from_chunks(test_chunks)
    indexer.save()

    results = indexer.search("网络协议", top_k=3)
    print(f"检索「网络协议」，命中 {len(results)} 个结果：")
    for r in results:
        print(f"  chunk_id={r.chunk_id}, score={r.score:.3f}, text={r.content[:30]}...")

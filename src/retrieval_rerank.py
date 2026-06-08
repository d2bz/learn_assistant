"""
RRF 合并重排模块 - Reciprocal Rank Fusion

功能：
1. RRF（Reciprocal Rank Fusion）：多路检索结果合并重排
2. 基于 child chunk → parent chunk 映射，返回父块级别结果

双路检索：向量检索 + BM25 关键词检索 → RRF 合并 → TopK 父块
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Annotated, TYPE_CHECKING

import config

if TYPE_CHECKING:
    from bm25_index import RetrievalResult


@dataclass
class MergedResult:
    """RRF 合并后的结果数据结构"""
    chunk_id: str
    content: str
    metadata: dict
    rrf_score: float
    sources: list[str] = field(default_factory=list)


def rrf_rerank(
    results: list["RetrievalResult"],
    k: int | None = None,
) -> list[MergedResult]:
    """
    RRF（Reciprocal Rank Fusion）多路结果合并重排。

    算法：对于每个检索结果累加 1/(k + rank)，k 默认 60。
    多路召回的同一 chunk 在各路的排名都会被累加，
    因此排名都靠前的 chunk 会获得更高的 RRF 分数。

    Args:
        results: 所有检索路返回的 RetrievalResult 列表
        k: RRF 超参数，默认 60（经验值）

    Returns:
        list[MergedResult]，按 RRF 分数降序排列
    """
    if k is None:
        k = config.RRF_K

    chunk_map: dict[str, dict] = defaultdict(lambda: {
        "content": "",
        "metadata": {},
        "chunk_id": "",
        "rrf_score": 0.0,
        "sources": [],
        "best_rank": float("inf"),
        "best_score": 0.0,
    })

    for r in results:
        if r.chunk_id in chunk_map:
            if r.score > chunk_map[r.chunk_id]["best_score"]:
                chunk_map[r.chunk_id]["content"] = r.content
                chunk_map[r.chunk_id]["metadata"] = r.metadata
                chunk_map[r.chunk_id]["best_score"] = r.score
        else:
            chunk_map[r.chunk_id]["content"] = r.content
            chunk_map[r.chunk_id]["metadata"] = r.metadata
            chunk_map[r.chunk_id]["chunk_id"] = r.chunk_id
            chunk_map[r.chunk_id]["best_score"] = r.score

        chunk_map[r.chunk_id]["rrf_score"] += 1 / (k + r.rank)
        if r.source not in chunk_map[r.chunk_id]["sources"]:
            chunk_map[r.chunk_id]["sources"].append(r.source)
        chunk_map[r.chunk_id]["best_rank"] = min(chunk_map[r.chunk_id]["best_rank"], r.rank)

    reranked = sorted(
        chunk_map.values(),
        key=lambda x: x["rrf_score"],
        reverse=True,
    )

    return [
        MergedResult(
            chunk_id=item["chunk_id"],
            content=item["content"],
            metadata=item["metadata"],
            rrf_score=item["rrf_score"],
            sources=item["sources"],
        )
        for item in reranked
    ]


def resolve_to_parents(
    merged: list[MergedResult],
    top_k: int = 5,
) -> list[dict]:
    """
    将 child-level 合并结果映射回 parent-level 父块。

    从 Chroma metadata["doc_id"] 获取 parent_id，
    再通过 LocalFileStore docstore 获取完整父块内容。

    Args:
        merged: RRF 合并后的 child-level 结果列表
        top_k: 返回的父块数量上限

    Returns:
        list[dict]，每个 dict 包含 content, metadata, score, sources
    """
    from pathlib import Path
    from langchain_core.documents import Document
    from langchain_classic.storage import LocalFileStore, create_kv_docstore

    root = Path(__file__).parent.parent.resolve()
    docstore_path = root / config.DOCSTORE_DIR

    if not docstore_path.exists():
        return [
            {
                "content": item.content,
                "metadata": item.metadata,
                "score": item.rrf_score,
                "sources": item.sources,
            }
            for item in merged[:top_k]
        ]

    fs = LocalFileStore(root_path=str(docstore_path))
    docstore = create_kv_docstore(fs)

    seen_parents: set[str] = set()
    final_results: list[dict] = []

    for item in merged:
        parent_id = item.metadata.get("doc_id")
        if not parent_id:
            continue
        if parent_id in seen_parents:
            continue
        seen_parents.add(parent_id)

        try:
            parent_docs = docstore.mget([parent_id])
            parent_doc = parent_docs[0] if parent_docs else None
        except Exception:
            parent_doc = None

        if parent_doc:
            content = (
                parent_doc.page_content
                if hasattr(parent_doc, "page_content")
                else str(parent_doc)
            )
        else:
            content = item.content

        final_results.append({
            "content": content.strip(),
            "metadata": {**item.metadata, "parent_id": parent_id},
            "score": item.rrf_score,
            "sources": item.sources,
        })

        if len(final_results) >= top_k:
            break

    if not final_results:
        for item in merged[:top_k]:
            final_results.append({
                "content": item.content,
                "metadata": item.metadata,
                "score": item.rrf_score,
                "sources": item.sources,
            })

    return final_results


def dual_retrieve_node(state: "GraphState") -> dict:
    """
    LangGraph 节点：双路检索（向量检索 + BM25 关键词检索）。

    对 multi_queries 中的每个 query 分别执行：
    1. 向量检索：Chroma similarity_search_with_score
    2. BM25 检索：从 bm25_index 获取

    然后对所有结果执行 RRF 合并。

    Args:
        state: GraphState，包含 multi_queries, book_id, rewritten_query

    Returns:
        更新后的 state，包含 context, sources
    """
    import time
    start = time.time()

    multi_queries = state.get("multi_queries", [])
    book_id = state.get("book_id") or None
    rewritten_query = state.get("rewritten_query", "")

    if not multi_queries:
        multi_queries = [state.get("question", "")]

    print(f"\n[dual_retrieve] ========== 双路检索开始 ==========")
    print(f"  改写后查询: {rewritten_query}")
    print(f"  多角度查询数: {len(multi_queries)}")
    print(f"  检索范围: {'全部教材' if not book_id else f'book_id={book_id}'}")
    print(f"  BM25 状态: {'启用' if config.BM25_ENABLED else '禁用'}")
    print(f"[dual_retrieve] ======================================\n")

    all_results: list = []

    vector_results = _vector_retrieve_multi(multi_queries, book_id)
    all_results.extend(vector_results)

    bm25_count = 0
    if config.BM25_ENABLED:
        bm25_results = _bm25_retrieve_multi(multi_queries, book_id)
        bm25_count = len(bm25_results)
        all_results.extend(bm25_results)

    print(f"[dual_retrieve] ========== 各路召回结果 ==========")
    print(f"  向量检索召回: {len(vector_results)} 个 child chunk")
    print(f"  BM25 检索召回: {bm25_count} 个 chunk")
    print(f"[dual_retrieve] ======================================\n")

    merged = rrf_rerank(all_results)

    print(f"[dual_retrieve] ========== RRF 合并结果 ==========")
    print(f"  合并前总数: {len(all_results)} 条（含跨路重复）")
    print(f"  合并后唯一 chunk 数: {len(merged)}")
    print(f"  Top5 RRF 分数:")
    for i, m in enumerate(merged[:5], 1):
        sources_str = "+".join(m.sources)
        preview = m.content[:60].replace("\n", " ")
        print(f"    {i}. RRF={m.rrf_score:.4f} [{sources_str}] {preview}...")
    print(f"[dual_retrieve] ======================================\n")

    duration_ms = int((time.time() - start) * 1000)

    trace_entry = {
        "node": "dual_retrieve",
        "title": "双路检索与合并",
        "status": "done",
        "duration_ms": duration_ms,
        "detail": (
            f"向量检索 {len(vector_results)} 个结果，"
            f"{'BM25 ' + str(len([r for r in all_results if hasattr(r, 'source') and r.source == 'bm25'])) + ' 个' if config.BM25_ENABLED else ''}，"
            f"RRF 合并后 {len(merged)} 个唯一 chunk"
        ),
        "inputs": {
            "multi_queries": multi_queries,
            "book_id": book_id or "全部",
        },
        "outputs": {
            "vector_count": len(vector_results),
            "bm25_count": len([r for r in all_results if hasattr(r, "source") and r.source == "bm25"]),
            "merged_count": len(merged),
        },
    }

    return {
        "merged": merged,
        "trace": [trace_entry],
    }


def _vector_retrieve_multi(
    queries: list[str],
    book_id: str | None,
) -> list:
    """
    对多个 query 并发执行向量检索，返回 RetrievalResult 列表。

    使用 ThreadPoolExecutor 并发发射所有 query 的检索任务，
    每个 query 独立经历：embedding → Chroma 查询 → child chunk 结果。
    RRF 合并和父块映射统一在 dual_retrieve_node 中进行。
    """
    from langchain_chroma import Chroma
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from pathlib import Path

    from bm25_index import RetrievalResult
    from embeddings import get_embedding_function

    try:
        embedding = get_embedding_function()
        vectorstore = Chroma(
            persist_directory=config.CHROMA_PERSIST_DIR,
            embedding_function=embedding,
            collection_name=config.CHROMA_CHILDREN_COLLECTION,
        )
    except Exception:
        return []

    search_k = config.TOP_K * config.VECTOR_SEARCH_K_MULTIPLIER

    def _search_single_query(query: str) -> tuple[str, list[RetrievalResult]]:
        """对单个 query 执行向量检索，返回 (query, results)。"""
        try:
            if book_id:
                raw = vectorstore.similarity_search_with_score(
                    query, k=search_k, filter={"book_id": book_id}
                )
            else:
                raw = vectorstore.similarity_search_with_score(query, k=search_k)
        except Exception:
            raw = []

        results: list[RetrievalResult] = []
        for rank, (doc, score) in enumerate(raw):
            results.append(RetrievalResult(
                chunk_id=doc.id,
                content=doc.page_content,
                metadata=doc.metadata,
                score=float(score),
                rank=rank,
                source="vector",
            ))

        return query, results

    all_flat: list[RetrievalResult] = []

    with ThreadPoolExecutor(max_workers=len(queries)) as executor:
        futures = {executor.submit(_search_single_query, q): q for q in queries}
        for future in as_completed(futures):
            query = futures[future]
            try:
                _, results = future.result()
                all_flat.extend(results)
                print(f"  [向量-'{query[:40]}'] Chroma返回{len(results)}个")
            except Exception as e:
                print(f"  [向量-'{query[:40]}'] 检索异常: {e}")

    deduplicated: dict[str, RetrievalResult] = {}
    for r in all_flat:
        if r.chunk_id not in deduplicated or r.score > deduplicated[r.chunk_id].score:
            deduplicated[r.chunk_id] = r

    print(f"  [向量-汇总] 并发检索{len(queries)}个query, 原始{len(all_flat)}个, 去重后{len(deduplicated)}个")

    return list(deduplicated.values())


def _bm25_retrieve_multi(
    queries: list[str],
    book_id: str | None,
) -> list:
    """
    对多个 query 并发执行 BM25 检索，返回 RetrievalResult 列表。

    BM25 匹配的是子块，RRF 合并和父块映射统一在 dual_retrieve_node 中进行。
    """
    from bm25_index import bm25_search, RetrievalResult
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if not config.BM25_ENABLED:
        return []

    def _search_single(q: str) -> tuple[str, list[RetrievalResult]]:
        r = bm25_search([q], book_id=book_id, top_k=config.BM25_TOP_K)
        return q, r

    all_results: list[RetrievalResult] = []
    with ThreadPoolExecutor(max_workers=len(queries)) as executor:
        futures = {executor.submit(_search_single, q): q for q in queries}
        for future in as_completed(futures):
            q = futures[future]
            try:
                _, results = future.result()
                all_results.extend(results)
                print(f"  [BM25-'{q[:40]}'] 命中{len(results)}个")
            except Exception as e:
                print(f"  [BM25-'{q[:40]}'] 检索异常: {e}")

    print(f"  [BM25-汇总] 并发检索{len(queries)}个query, 共{len(all_results)}个结果")
    return all_results


def _format_parent_results(results: list[dict]) -> str:
    """将父块结果列表格式化为上下文字符串（复用自 rag_graph）"""
    if not results:
        return "（知识库中未找到相关内容）"

    formatted = []
    for i, r in enumerate(results, 1):
        metadata = r.get("metadata", {})
        chapter = metadata.get("chapter", "未知章节")
        source = metadata.get("source", "未知来源")
        content = r.get("content", "").strip()
        formatted.append(f"【文档 {i}】（来源：{source}，章节：{chapter}）\n{content}")

    return "\n\n".join(formatted)


def rerank_node(state: "GraphState") -> dict:
    """
    LangGraph 节点：调用 qwen3-rerank 对子块重排，然后按 parent 聚合返回 top-k 父块。

    流程：
    1. 从 state["merged"] 取出 RRF 合并后的子块
    2. 调用 DashScope qwen3-rerank 重排
    3. 取 top-N 子块，按 parent_id 聚合
    4. parent_score = max(child_score) + α·log(1+hit_count)
    5. 排序取 top-k 父块，格式化为 context
    """
    import time
    import math

    start = time.time()

    merged = state.get("merged", [])
    rewritten_query = state.get("rewritten_query", state.get("question", ""))

    if not merged:
        return {
            "sources": [],
            "context": "（知识库中未找到相关内容）",
            "trace": [{
                "node": "rerank",
                "title": "重排",
                "status": "done",
                "duration_ms": int((time.time() - start) * 1000),
                "detail": "merged 为空，跳过重排",
                "inputs": {},
                "outputs": {"final_count": 0},
            }],
        }

    if not config.RERANK_ENABLED:
        final_results = resolve_to_parents(merged, top_k=config.TOP_K)
        context = _format_parent_results(final_results)
        return {
            "sources": final_results,
            "context": context,
            "trace": [{
                "node": "rerank",
                "title": "重排",
                "status": "done",
                "duration_ms": int((time.time() - start) * 1000),
                "detail": "RERANK_ENABLED=False，跳过重排，直接映射",
                "inputs": {"merged_count": len(merged)},
                "outputs": {"final_count": len(final_results)},
            }],
        }

    candidates = merged[: config.RERANK_TOP_N_CHILDREN]
    documents = [item.content for item in candidates]

    print(f"\n[rerank] ========== 重排开始 ==========")
    print(f"  查询: {rewritten_query}")
    print(f"  候选子块数: {len(documents)}")
    print(f"  模型: {config.RERANK_MODEL}")
    print(f"[rerank] ======================================\n")

    try:
        from http import HTTPStatus
        import dashscope

        resp = dashscope.TextReRank.call(
            model=config.RERANK_MODEL,
            query=rewritten_query,
            documents=documents,
            top_n=len(documents),
            return_documents=True,
        )

        if resp.status_code != HTTPStatus.OK:
            raise RuntimeError(f"Rerank API error {resp.status_code}: {resp.message}")

        reranked_items = resp.output["results"]

        print(f"[rerank] ========== 重排结果 ==========")
        print(f"  返回结果数: {len(reranked_items)}")
        for i, item in enumerate(reranked_items[:5], 1):
            print(f"    {i}. index={item.get('index')} relevance_score={item.get('relevance_score', 0):.4f}")
        print(f"[rerank] ======================================\n")

    except Exception as e:
        print(f"[rerank] 重排失败，降级到 RRF 分数: {e}")
        reranked_items = [
            {"index": i, "relevance_score": item.rrf_score}
            for i, item in enumerate(candidates)
        ]

    child_scores: dict[int, float] = {
        item["index"]: item["relevance_score"]
        for item in reranked_items
    }

    parent_map: dict[str, dict] = {}
    for i, item in enumerate(candidates):
        parent_id = item.metadata.get("doc_id", f"no_parent_{i}")
        score = child_scores.get(i, 0.0)

        if parent_id not in parent_map:
            parent_map[parent_id] = {
                "children": [],
                "max_score": score,
            }
        parent_map[parent_id]["children"].append(i)
        if score > parent_map[parent_id]["max_score"]:
            parent_map[parent_id]["max_score"] = score

    for parent_id, data in parent_map.items():
        hit_count = len(data["children"])
        data["parent_score"] = data["max_score"] + config.PARENT_COVERAGE_WEIGHT * math.log(1 + hit_count)

    sorted_parents = sorted(
        parent_map.items(),
        key=lambda x: x[1]["parent_score"],
        reverse=True,
    )
    top_parents = sorted_parents[: config.TOP_K]

    print(f"[rerank] ========== Parent 聚合结果 ==========")
    print(f"  唯一父块数: {len(parent_map)}")
    print(f"  Top{len(top_parents)} 父块:")
    for i, (parent_id, data) in enumerate(top_parents, 1):
        print(f"    {i}. parent_id={parent_id[:30]} max_score={data['max_score']:.4f} "
              f"hit={len(data['children'])} parent_score={data['parent_score']:.4f}")
    print(f"[rerank] ======================================\n")

    final_results: list[dict] = []
    for parent_id, data in top_parents:
        child_indices = data["children"]
        child_items = [candidates[idx] for idx in child_indices]
        child_item = child_items[0]

        docstore_parent_content = None
        from pathlib import Path
        from langchain_core.documents import Document
        from langchain_classic.storage import LocalFileStore, create_kv_docstore

        root = Path(__file__).parent.parent.resolve()
        docstore_path = root / config.DOCSTORE_DIR
        if docstore_path.exists():
            try:
                fs = LocalFileStore(root_path=str(docstore_path))
                docstore = create_kv_docstore(fs)
                parent_docs = docstore.mget([parent_id])
                if parent_docs and parent_docs[0]:
                    doc = parent_docs[0]
                    docstore_parent_content = (
                        doc.page_content
                        if hasattr(doc, "page_content")
                        else str(doc)
                    )
            except Exception:
                pass

        content = docstore_parent_content or child_item.content
        final_results.append({
            "content": content.strip(),
            "metadata": {**child_item.metadata, "parent_id": parent_id},
            "score": data["parent_score"],
            "sources": child_item.sources,
            "rerank_max_score": data["max_score"],
            "rerank_hit_count": len(child_indices),
        })

    context = _format_parent_results(final_results)
    duration_ms = int((time.time() - start) * 1000)

    trace_entry = {
        "node": "rerank",
        "title": "重排与聚合",
        "status": "done",
        "duration_ms": duration_ms,
        "detail": (
            f"候选子块 {len(candidates)} 个，重排后聚合到 "
            f"{len(parent_map)} 个唯一父块，取 top {len(final_results)}"
        ),
        "inputs": {
            "merged_count": len(merged),
            "candidates": len(candidates),
            "query": rewritten_query[:100],
        },
        "outputs": {
            "unique_parents": len(parent_map),
            "final_count": len(final_results),
            "top_scores": [round(d["score"], 3) for d in final_results[:3]],
        },
    }

    return {
        "sources": final_results,
        "context": context,
        "trace": [trace_entry],
    }


if __name__ == "__main__":
    from bm25_index import RetrievalResult

    results = [
        RetrievalResult(chunk_id="c1", content="内容1", metadata={}, score=0.9, rank=0, source="vector"),
        RetrievalResult(chunk_id="c2", content="内容2", metadata={}, score=0.8, rank=1, source="vector"),
        RetrievalResult(chunk_id="c1", content="内容1", metadata={}, score=0.7, rank=2, source="bm25"),
        RetrievalResult(chunk_id="c3", content="内容3", metadata={}, score=0.6, rank=0, source="bm25"),
        RetrievalResult(chunk_id="c4", content="内容4", metadata={}, score=0.5, rank=3, source="vector"),
    ]

    merged = rrf_rerank(results)
    print("RRF 合并结果（按 RRF 分数降序）：")
    for m in merged:
        print(f"  chunk_id={m.chunk_id}, rrf_score={m.rrf_score:.3f}, sources={m.sources}")

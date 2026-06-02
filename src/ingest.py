"""
向量化入库入口 - 独立 CLI 工具

将教材文档切割并向量化，持久化到 Chroma 向量数据库。

使用方法:
    cd d:/zhuo mian/shits/work/five
    python src/ingest.py --document docs/现代汉语教程.txt  # 从原始文档入库
    python src/ingest.py --document docs/ --force           # 入库整个目录
    python src/ingest.py --stats                           # 查看向量库统计
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# 确保 src/ 目录在 sys.path 中
_src_dir = Path(__file__).parent.resolve()
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import config
from document_processor import DocumentProcessor, SplitStrategy
import embeddings


def _setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_chunks_from_documents(
    paths: list[str],
    strategy: SplitStrategy,
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict]:
    """从原始文档文件生成 chunks"""
    processor = DocumentProcessor(
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    all_chunks = []
    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            logging.warning(f"文件不存在，跳过: {path_str}")
            continue

        if path.is_dir():
            supported = {".txt", ".md"}
            files = [
                p for p in path.rglob("*")
                if p.is_file() and p.suffix in supported
            ]
            if not files:
                logging.warning(f"目录中未找到支持的文档（.txt / .md）: {path_str}")
            for f in files:
                logging.info(f"处理文档: {f}")
                try:
                    results = processor.process(f)
                    chunks = [c.to_langchain_doc() for c in results]
                    for c in chunks:
                        all_chunks.append({
                            "content": c.page_content,
                            "metadata": dict(c.metadata),
                        })
                except Exception as e:
                    logging.error(f"处理 {f} 失败: {e}")
            continue

        logging.info(f"处理文档: {path}")
        try:
            results = processor.process(path)
            chunks = [c.to_langchain_doc() for c in results]
            for c in chunks:
                all_chunks.append({
                    "content": c.page_content,
                    "metadata": dict(c.metadata),
                })
        except Exception as e:
            logging.error(f"处理 {path} 失败: {e}")

    return all_chunks


def _print_result(result: dict):
    """格式化打印入库结果"""
    status = result["status"]
    print()
    print(f"  状态    : {status}")
    print(f"  Chunks  : {result['total_chunks']}")
    print(f"  向量    : {result['vector_count']}")
    if result.get("new_vectors", 0) > 0:
        print(f"  新增向量: {result['new_vectors']}")
    print(f"  路径    : {result['persist_dir']}")


def cmd_ingest(chunks: list, force: bool):
    """执行向量化入库"""
    start = time.time()
    result = embeddings.ingest(chunks, force_rebuild=force)
    elapsed = time.time() - start

    _print_result(result)
    print(f"  耗时    : {elapsed:.1f}s")


def cmd_stats():
    """查看向量库统计"""
    persist_dir = config.CHROMA_PERSIST_DIR
    if not os.path.exists(persist_dir):
        print("向量库目录不存在（尚未入库）")
        return

    from langchain_chroma import Chroma
    from langchain_community.embeddings import DashScopeEmbeddings

    embeddings_fn = DashScopeEmbeddings(
        model=config.EMBEDDING_MODEL,
        dashscope_api_key=config.API_KEY,
    )
    vs = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings_fn,
        collection_name="knowledge_base",
    )

    meta = embeddings.load_meta(persist_dir)
    count = vs._collection.count()
    all_data = vs._collection.get()

    # 按 source 统计
    sources: dict[str, int] = {}
    for m in all_data.get("metadatas", []):
        src = m.get("source", "unknown") if m else "unknown"
        sources[src] = sources.get(src, 0) + 1

    print()
    print(f"  向量总数 : {count}")
    print(f"  Chunks哈希: {meta.get('chunks_hash', 'N/A')}")
    print(f"  持久化目录: {persist_dir}")
    print(f"  文档来源  :")
    for src, cnt in sorted(sources.items()):
        print(f"    {src}: {cnt} 条")


def main():
    parser = argparse.ArgumentParser(
        description="向量化入库 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--document", "-d",
        type=str,
        nargs="+",
        required=True,
        help="指定要入库的文档文件或目录",
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="强制重建（清空旧向量数据）",
    )
    parser.add_argument(
        "--stats", "-s",
        action="store_true",
        help="查看向量库统计信息",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="textbook_aware",
        choices=["chapter_aware", "paragraph", "hierarchical", "recursive", "textbook_aware"],
        help="文档切割策略（默认: textbook_aware）",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=600,
        help="块大小（字符数，默认 600）",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=80,
        help="块重叠大小（字符数，默认 80）",
    )
    parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="显示详细日志",
    )

    args = parser.parse_args()
    _setup_logging(args.verbose)

    # --stats
    if args.stats:
        cmd_stats()
        return

    # 构建 chunks
    logging.info(f"从原始文档生成 chunks（策略={args.strategy}）")
    chunks = _build_chunks_from_documents(
        paths=args.document,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if not chunks:
        logging.error("没有可入库的 chunks")
        sys.exit(1)

    cmd_ingest(chunks, args.force)


if __name__ == "__main__":
    main()

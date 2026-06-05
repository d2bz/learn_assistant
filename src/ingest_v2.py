"""
向量化入库工具 v2 - 父子块分割策略

使用 LangChain ParentDocumentRetriever 实现父子块分割：
- 父块 → LocalFileStore (data/docstore/)
- 子块 → Chroma (chroma_db, collection: knowledge_base_children)

使用方法:
    cd d:/zhuo mian/shits/work/learn_assistant
    python src/ingest_v2.py --file docs/现代汉语教程.txt
    python src/ingest_v2.py --file docs/ --force
    python src/ingest_v2.py --stats
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from langchain_core.documents import Document

import config

_src_dir = Path(__file__).parent.resolve()
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import parent_child_retriever


def _setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_text_file(file_path: Path) -> Document:
    """加载单个文本文件为 LangChain Document"""
    raw_content = file_path.read_text(encoding="utf-8")
    content = raw_content.strip()

    lines = content.split("\n")
    if lines and lines[0].strip() and not lines[0].strip().startswith("#"):
        title_line = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        content = f"{title_line}\n\n{body}"

    return Document(
        page_content=content,
        metadata={
            "source": str(file_path.name),
            "file_path": str(file_path),
        }
    )


def _ingest_file(
    file_path: Path,
    parent_chunk_size: int,
    child_chunk_size: int,
    child_overlap: int,
) -> dict:
    """入库单个文件"""
    if not file_path.exists():
        return {"status": "error", "message": f"文件不存在: {file_path}"}

    if file_path.is_dir():
        supported = {".txt", ".md"}
        files = [p for p in file_path.rglob("*") if p.is_file() and p.suffix in supported]
        total_docs = 0
        for f in files:
            logging.info(f"处理文档: {f}")
            try:
                doc = _load_text_file(f)
                result = parent_child_retriever.ingest_documents_with_retriever(
                    [doc],
                    parent_chunk_size=parent_chunk_size,
                    child_chunk_size=child_chunk_size,
                    child_overlap=child_overlap,
                )
                if result["status"] == "success":
                    total_docs += result["doc_count"]
            except Exception as e:
                logging.error(f"处理 {f} 失败: {e}")
        return {"status": "success", "doc_count": total_docs}

    logging.info(f"处理文档: {file_path}")
    doc = _load_text_file(file_path)
    return parent_child_retriever.ingest_documents_with_retriever(
        [doc],
        parent_chunk_size=parent_chunk_size,
        child_chunk_size=child_chunk_size,
        child_overlap=child_overlap,
    )


def cmd_stats():
    """查看向量库统计"""
    import logging

    chroma_dir = config.CHROMA_PERSIST_DIR
    docstore_dir = Path(__file__).parent.parent.resolve() / config.DOCSTORE_DIR

    if not os.path.exists(chroma_dir):
        print("向量库目录不存在（尚未入库）")
        return

    from langchain_chroma import Chroma
    from .embeddings import get_embedding_function

    embedding = get_embedding_function()

    vs = Chroma(
        persist_directory=chroma_dir,
        embedding_function=embedding,
        collection_name=config.CHROMA_CHILDREN_COLLECTION,
    )

    child_count = vs._collection.count()
    doc_files = list(docstore_dir.glob("*")) if docstore_dir.exists() else []
    parent_count = len(doc_files)

    bm25_count = 0
    try:
        from bm25_index import BM25Indexer
        indexer = BM25Indexer()
        indexer.load()
        bm25_count = indexer.size
    except Exception:
        pass

    print()
    print(f"  子块向量数 : {child_count}")
    print(f"  父块文档数 : {parent_count}")
    print(f"  BM25 chunk数 : {bm25_count}")
    print(f"  Chroma 目录 : {chroma_dir}")
    print(f"  Chroma collection: {config.CHROMA_CHILDREN_COLLECTION}")
    print(f"  Docstore 目录: {docstore_dir}")
    print(f"  父子块配置 : parent≤{config.MAX_PARENT_TOKENS} tokens, child≤{config.MAX_CHILD_TOKENS} tokens")


def main():
    parser = argparse.ArgumentParser(
        description="父子块分割策略入库工具 (v2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        nargs="+",
        required=True,
        help="指定要入库的文档文件或目录",
    )
    parser.add_argument(
        "--force", "-F",
        action="store_true",
        help="强制重建（清空旧数据后重新入库）",
    )
    parser.add_argument(
        "--stats", "-s",
        action="store_true",
        help="查看向量库统计信息",
    )
    parser.add_argument(
        "--parent-size",
        type=int,
        default=config.MAX_PARENT_TOKENS,
        help=f"父块 token 上限（默认 {config.MAX_PARENT_TOKENS}）",
    )
    parser.add_argument(
        "--child-size",
        type=int,
        default=config.MAX_CHILD_TOKENS,
        help=f"子块 token 上限（默认 {config.MAX_CHILD_TOKENS}）",
    )
    parser.add_argument(
        "--child-overlap",
        type=int,
        default=config.CHUNK_OVERLAP,
        help=f"子块重叠（字符数，默认 {config.CHUNK_OVERLAP}）",
    )
    parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="显示详细日志",
    )

    args = parser.parse_args()

    if args.stats:
        cmd_stats()
        return

    _setup_logging(args.verbose)

    if args.force:
        logging.info("强制重建，清空旧数据...")
        import shutil
        chroma_dir = Path(config.CHROMA_PERSIST_DIR)
        docstore_dir = Path(__file__).parent.parent.resolve() / config.DOCSTORE_DIR
        if chroma_dir.exists():
            shutil.rmtree(str(chroma_dir), ignore_errors=True)
        if docstore_dir.exists():
            shutil.rmtree(str(docstore_dir), ignore_errors=True)
        bm25_path = Path(__file__).parent.parent.resolve() / config.BM25_INDEX_PATH
        if bm25_path.exists():
            bm25_path.unlink()
            logging.info(f"BM25 索引已清空：{bm25_path}")
        logging.info("旧数据已清空")

    total_docs = 0
    start = time.time()
    for path_str in args.file:
        path = Path(path_str).resolve()
        result = _ingest_file(
            path,
            parent_chunk_size=args.parent_size,
            child_chunk_size=args.child_size,
            child_overlap=args.child_overlap,
        )
        if result["status"] == "success":
            total_docs += result["doc_count"]
        else:
            logging.error(f"入库失败: {result.get('message', '未知错误')}")

    elapsed = time.time() - start
    bm25_count = 0
    try:
        from bm25_index import BM25Indexer
        indexer = BM25Indexer()
        indexer.load()
        bm25_count = indexer.size
    except Exception:
        pass
    print()
    print(f"  状态    : 成功")
    print(f"  文档数  : {total_docs}")
    print(f"  BM25索引: {bm25_count} 个 chunks")
    print(f"  耗时    : {elapsed:.1f}s")
    print(f"  父块大小: {args.parent_size}")
    print(f"  子块大小: {args.child_size}")
    print(f"  子块重叠: {args.child_overlap}")


if __name__ == "__main__":
    main()

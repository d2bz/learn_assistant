"""
教材管理器 - 管理系统中的教材元数据
每个上传的教材对应一条元数据记录，存储在 data/textbooks.json 中。
"""

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

TEXTBOOKS_FILE = "data/textbooks.json"


def _get_root() -> Path:
    return Path(__file__).parent.parent.resolve()


def _get_textbooks_file() -> Path:
    root = _get_root()
    path = root / TEXTBOOKS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_all() -> list[dict]:
    path = _get_textbooks_file()
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_all(books: list[dict]) -> None:
    path = _get_textbooks_file()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(books, f, ensure_ascii=False, indent=2)


def register_textbook(
    filename: str,
    title: str,
    file_size: int,
    file_path: str,
) -> dict:
    """注册一本新教材

    Args:
        filename: 原始文件名
        title: 教材标题（从文件名或内容提取）
        file_size: 文件大小（字节）
        file_path: 文件存储路径

    Returns:
        教材元数据字典
    """
    book_id = str(uuid.uuid4())[:8]
    book = {
        "id": book_id,
        "filename": filename,
        "title": title,
        "file_size": file_size,
        "file_path": file_path,
        "status": "uploaded",
        "chunk_count": 0,
        "vectorized": False,
        "outline_generated": False,
        "quiz_generated": False,
    }

    books = _load_all()
    books.append(book)
    _save_all(books)

    logger.info(f"教材已注册: {title} (ID: {book_id})")
    return book


def get_textbook(book_id: str) -> Optional[dict]:
    """根据ID获取教材元数据"""
    books = _load_all()
    for b in books:
        if b["id"] == book_id:
            return b
    return None


def list_textbooks() -> list[dict]:
    """列出所有教材"""
    return _load_all()


def update_textbook(book_id: str, **kwargs) -> bool:
    """更新教材元数据"""
    books = _load_all()
    for b in books:
        if b["id"] == book_id:
            b.update(kwargs)
            _save_all(books)
            return True
    return False


def delete_textbook(book_id: str) -> bool:
    """删除教材记录"""
    books = _load_all()
    original_len = len(books)
    books = [b for b in books if b["id"] != book_id]
    if len(books) < original_len:
        _save_all(books)
        return True
    return False

"""
错题本存储器 - 管理错题记录的持久化存储
错题数据存储在 data/wrong_answers.json 中。
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

WRONG_ANSWERS_FILE = "data/wrong_answers.json"


def _get_root() -> Path:
    return Path(__file__).parent.parent.resolve()


def _get_file() -> Path:
    root = _get_root()
    path = root / WRONG_ANSWERS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_all() -> dict:
    path = _get_file()
    if not path.exists():
        return {"version": "1.0", "entries": [], "stats": {"total": 0, "by_book": {}}}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_all(data: dict) -> None:
    path = _get_file()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _rebuild_stats(data: dict) -> dict:
    """根据 entries 重新计算统计数据"""
    total = len(data["entries"])
    by_book: dict[str, int] = {}
    for entry in data["entries"]:
        book_id = entry.get("book_id", "unknown")
        by_book[book_id] = by_book.get(book_id, 0) + 1
    data["stats"] = {"total": total, "by_book": by_book}
    return data


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def add_entry(
    question: str,
    options: list[dict],
    correct_answer: str,
    user_answer: str,
    explanation: str,
    book_id: str,
    book_title: str,
    chapter_id: Optional[str] = None,
    chapter_title: Optional[str] = None,
) -> dict:
    """添加一条错题记录"""
    data = _load_all()

    entry = {
        "id": f"wa_{len(data['entries']) + 1}_{int(datetime.now(timezone.utc).timestamp())}",
        "question": question,
        "options": options,
        "correct_answer": correct_answer.upper(),
        "user_answer": user_answer.upper(),
        "explanation": explanation,
        "book_id": book_id,
        "book_title": book_title,
        "chapter_id": chapter_id or "",
        "chapter_title": chapter_title or "",
        "added_at": _utc_now(),
        "reviewed": False,
        "reviewed_at": None,
    }

    data["entries"].append(entry)
    data = _rebuild_stats(data)
    _save_all(data)

    logger.info(f"[wrong_answer] 添加错题: book={book_title}, chapter={chapter_title}")
    return entry


def list_entries(
    book_id: Optional[str] = None,
    chapter_id: Optional[str] = None,
    reviewed: Optional[bool] = None,
) -> list[dict]:
    """查询错题记录，支持过滤"""
    data = _load_all()
    entries = data["entries"]

    if book_id:
        entries = [e for e in entries if e.get("book_id") == book_id]
    if chapter_id:
        entries = [e for e in entries if e.get("chapter_id") == chapter_id]
    if reviewed is not None:
        entries = [e for e in entries if e.get("reviewed") == reviewed]

    return entries


def get_entries_grouped_by_book() -> dict[str, dict]:
    """按教材分组返回错题，每组内按章节细分"""
    data = _load_all()
    grouped: dict[str, dict] = {}

    for entry in data["entries"]:
        book_id = entry.get("book_id", "unknown")
        book_title = entry.get("book_title", "未知教材")
        chapter_id = entry.get("chapter_id", "") or ""
        chapter_title = entry.get("chapter_title", "") or "未分类"

        if book_id not in grouped:
            grouped[book_id] = {
                "book_id": book_id,
                "book_title": book_title,
                "total": 0,
                "reviewed_count": 0,
                "chapters": {},
            }

        grouped[book_id]["total"] += 1
        if entry.get("reviewed"):
            grouped[book_id]["reviewed_count"] += 1

        if chapter_id not in grouped[book_id]["chapters"]:
            grouped[book_id]["chapters"][chapter_id] = {
                "chapter_id": chapter_id,
                "chapter_title": chapter_title,
                "total": 0,
                "reviewed_count": 0,
                "entries": [],
            }

        grouped[book_id]["chapters"][chapter_id]["total"] += 1
        if entry.get("reviewed"):
            grouped[book_id]["chapters"][chapter_id]["reviewed_count"] += 1
        grouped[book_id]["chapters"][chapter_id]["entries"].append(entry)

    return grouped


def get_entry(entry_id: str) -> Optional[dict]:
    """根据ID获取单条错题"""
    data = _load_all()
    for e in data["entries"]:
        if e["id"] == entry_id:
            return e
    return None


def delete_entry(entry_id: str) -> bool:
    """删除一条错题记录"""
    data = _load_all()
    original_len = len(data["entries"])
    data["entries"] = [e for e in data["entries"] if e["id"] != entry_id]
    if len(data["entries"]) < original_len:
        data = _rebuild_stats(data)
        _save_all(data)
        logger.info(f"[wrong_answer] 删除错题: {entry_id}")
        return True
    return False


def mark_reviewed(entry_id: str) -> bool:
    """标记为已复习"""
    data = _load_all()
    for e in data["entries"]:
        if e["id"] == entry_id:
            e["reviewed"] = True
            e["reviewed_at"] = _utc_now()
            _save_all(data)
            return True
    return False


def mark_unreviewed(entry_id: str) -> bool:
    """取消已复习标记"""
    data = _load_all()
    for e in data["entries"]:
        if e["id"] == entry_id:
            e["reviewed"] = False
            e["reviewed_at"] = None
            _save_all(data)
            return True
    return False


def delete_entries_by_book(book_id: str) -> int:
    """删除某教材下的所有错题，返回删除数量"""
    data = _load_all()
    original = len(data["entries"])
    data["entries"] = [e for e in data["entries"] if e.get("book_id") != book_id]
    deleted = original - len(data["entries"])
    if deleted > 0:
        data = _rebuild_stats(data)
        _save_all(data)
        logger.info(f"[wrong_answer] 删除教材 {book_id} 下 {deleted} 条错题")
    return deleted


def get_stats() -> dict:
    """获取错题本统计数据"""
    data = _load_all()
    total = len(data["entries"])
    reviewed = sum(1 for e in data["entries"] if e.get("reviewed"))
    by_book: dict[str, int] = {}
    for e in data["entries"]:
        book_id = e.get("book_id", "unknown")
        by_book[book_id] = by_book.get(book_id, 0) + 1
    return {
        "total": total,
        "reviewed": reviewed,
        "unreviewed": total - reviewed,
        "by_book": by_book,
    }

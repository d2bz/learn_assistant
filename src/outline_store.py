"""
大纲存储模块 - 课程大纲的持久化存储
每个教材对应一个大纲文件，存储在 data/outlines/ 目录下。
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger(__name__)

OUTLINES_DIR = "data/outlines"


def _get_outlines_dir() -> Path:
    """获取大纲存储目录"""
    root = Path(__file__).parent.parent.resolve()
    out_dir = root / OUTLINES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _outline_path(book_id: str) -> Path:
    """获取指定教材的大纲文件路径"""
    safe_id = book_id.replace("/", "_").replace("\\", "_").replace(":", "_")
    return _get_outlines_dir() / f"{safe_id}.json"


# ============================
# 大纲数据模型
# ============================


def create_outline(
    book_id: str,
    book_title: str,
    outline_data: dict,
) -> dict:
    """创建并保存课程大纲

    Args:
        book_id: 教材唯一标识
        book_title: 教材标题
        outline_data: 大纲数据，格式：
            {
                "title": str,           # 课程名称
                "subject": str,          # 学科
                "description": str,      # 课程简介
                "chapters": [
                    {
                        "id": str,       # 章节ID
                        "title": str,    # 章节标题
                        "description": str,  # 章节描述
                        "key_points": list[str],  # 核心知识点
                        "sections": [
                            {
                                "id": str,
                                "title": str,
                                "description": str,
                                "key_points": list[str],
                            }
                        ]
                    }
                ]
            }

    Returns:
        保存后的大纲字典（包含 metadata）
    """
    path = _outline_path(book_id)

    outline = {
        "metadata": {
            "book_id": book_id,
            "book_title": book_title,
            "version": "1.0",
        },
        **outline_data,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(outline, f, ensure_ascii=False, indent=2)

    logger.info(f"大纲已保存: {path}")
    return outline


def get_outline(book_id: str) -> Optional[dict]:
    """获取指定教材的大纲

    Args:
        book_id: 教材唯一标识

    Returns:
        大纲字典，不存在则返回 None
    """
    path = _outline_path(book_id)
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def delete_outline(book_id: str) -> bool:
    """删除指定教材的大纲

    Args:
        book_id: 教材唯一标识

    Returns:
        是否删除成功
    """
    path = _outline_path(book_id)
    if path.exists():
        path.unlink()
        logger.info(f"大纲已删除: {path}")
        return True
    return False


def list_outlines() -> list[dict]:
    """列出所有已保存的大纲概要

    Returns:
        大纲元数据列表
    """
    out_dir = _get_outlines_dir()
    summaries = []

    for path in out_dir.glob("*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            meta = data.get("metadata", {})
            summaries.append({
                "book_id": meta.get("book_id", path.stem),
                "book_title": meta.get("book_title", path.stem),
                "version": meta.get("version", "1.0"),
                "chapter_count": len(data.get("chapters", [])),
                "course_title": data.get("title", ""),
            })
        except Exception as e:
            logger.warning(f"加载大纲文件失败 {path}: {e}")

    return summaries


def update_chapter_content(
    book_id: str,
    chapter_id: str,
    content: str,
) -> bool:
    """更新章节的学习内容

    Args:
        book_id: 教材ID
        chapter_id: 章节ID
        content: 生成的章节学习内容

    Returns:
        是否更新成功
    """
    outline = get_outline(book_id)
    if not outline:
        return False

    updated = False
    for chapter in outline.get("chapters", []):
        if chapter.get("id") == chapter_id:
            chapter["generated_content"] = content
            updated = True
            break

    if updated:
        path = _outline_path(book_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)

    return updated

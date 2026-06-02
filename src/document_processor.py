"""文档加载与切割模块

基于 LangChain 框架，实现业务文档的加载与切割功能。
支持多种文本切割策略：按章节、按段落、按字符数等。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownTextSplitter,
    Language,
)


# ============================================================================
# 数据结构定义
# ============================================================================

@dataclass
class ChunkMetadata:
    """切割块元数据"""
    source: str
    chunk_index: int
    total_chunks: int
    split_strategy: str
    chapter: str | None = None
    section: str | None = None
    level: int = 0
    book_id: str | None = None
    book_title: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    char_count: int = 0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "split_strategy": self.split_strategy,
            "chapter": self.chapter,
            "section": self.section,
            "level": self.level,
            "book_id": self.book_id or "",
            "book_title": self.book_title or "",
            "start_line": self.start_line,
            "end_line": self.end_line,
            "char_count": self.char_count,
        }


@dataclass
class ChunkResult:
    """切割结果"""
    content: str
    metadata: ChunkMetadata

    def to_langchain_doc(self) -> Document:
        return Document(
            page_content=self.content,
            metadata=self.metadata.to_dict()
        )


# ============================================================================
# 文档加载器
# ============================================================================

class DocumentLoader:
    """文档加载器

    支持加载纯文本文件和 Markdown 文件。
    """

    SUPPORTED_EXTENSIONS = {".txt", ".md"}

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        if self.file_path.suffix not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的文件类型: {self.file_path.suffix}，"
                f"支持的类型: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )

    def load(self) -> Document:
        """加载文档内容"""
        raw_content = self.file_path.read_text(encoding="utf-8")

        lines = raw_content.split("\n")
        first_line = lines[0].strip() if lines else ""
        is_title = first_line and not first_line.startswith("#") and not first_line.startswith("第")

        if is_title and not first_line.startswith("#"):
            heading = f"# {first_line}\n\n"
            body = "\n".join(lines[1:]).strip()
            full_content = heading + body
        else:
            full_content = raw_content.strip()

        doc = Document(
            page_content=full_content,
            metadata={
                "source": str(self.file_path.name),
                "file_path": str(self.file_path),
                "total_lines": len(lines),
                "total_chars": len(full_content),
            }
        )
        return doc


# ============================================================================
# 文档切割器
# ============================================================================

class ChapterAwareSplitter:
    """章节感知切割器

    识别文档中的章节结构，按章节切割，同时保持块大小可控。
    章节标题模式：
    - 第X章 / 第X条（中文数字）
    - 第X章 / 第X条（阿拉伯数字）
    - # 一级标题
    - ## 二级标题
    """

    CHAPTER_PATTERNS = [
        r"^第[一二三四五六七八九十百千零〇\d]+[章节条款节]",
        r"^#{1,6}\s+",
        r"^[零一二三四五六七八九十百千零〇\d]+[、.．]\s+",
    ]

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def _is_chapter_header(self, line: str) -> bool:
        stripped = line.strip()
        for pattern in self.CHAPTER_PATTERNS:
            if re.match(pattern, stripped):
                return True
        return False

    def _extract_chapter(self, line: str) -> str | None:
        stripped = line.strip()
        if self._is_chapter_header(stripped):
            cleaned = re.sub(r"^#+\s*", "", stripped)
            cleaned = re.sub(r"^第[一二三四五六七八九十百千零〇\d]+[章节条款节]?\s*", "", cleaned)
            return cleaned.strip()
        return None

    def split(self, doc: Document) -> list[ChunkResult]:
        """按章节切割文档"""
        lines = doc.page_content.split("\n")
        chapters: list[tuple[str | None, list[str]]] = [(None, [])]
        current_chapter: str | None = None

        for line in lines:
            chapter = self._extract_chapter(line)
            if chapter:
                current_chapter = chapter
                chapters.append((current_chapter, []))
            chapters[-1][1].append(line)

        results: list[ChunkResult] = []
        for chapter_name, chapter_lines in chapters:
            chapter_text = "\n".join(chapter_lines).strip()
            if not chapter_text:
                continue

            if len(chapter_text) <= self.chunk_size:
                if len(chapter_text.strip()) < self.min_chunk_size:
                    continue
                results.append(ChunkResult(
                    content=chapter_text,
                    metadata=ChunkMetadata(
                        source=doc.metadata["source"],
                        chunk_index=len(results),
                        total_chunks=0,
                        split_strategy="chapter_aware",
                        chapter=chapter_name,
                        char_count=len(chapter_text),
                    )
                ))
            else:
                sub_chunks = self._split_large_chunk(chapter_text, chapter_name, doc)
                results.extend(sub_chunks)

        total = len(results)
        for i, r in enumerate(results):
            r.metadata.total_chunks = total
            r.metadata.chunk_index = i

        return results

    def _split_large_chunk(
        self,
        text: str,
        chapter: str | None,
        doc: Document
    ) -> list[ChunkResult]:
        """切割大块文本"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )
        sub_texts = splitter.split_text(text)

        results: list[ChunkResult] = []
        for i, sub_text in enumerate(sub_texts):
            if len(sub_text.strip()) < self.min_chunk_size and i < len(sub_texts) - 1:
                continue
            stripped = sub_text.strip()
            if not stripped:
                continue
            results.append(ChunkResult(
                content=sub_text.strip(),
                metadata=ChunkMetadata(
                    source=doc.metadata["source"],
                    chunk_index=i,
                    total_chunks=len(sub_texts),
                    split_strategy="recursive_char",
                    chapter=chapter,
                    char_count=len(sub_text.strip()),
                )
            ))
        return results


class ParagraphSplitter:
    """段落切割器

    将文档按段落切割，每个段落作为一个独立的块。
    """

    def __init__(
        self,
        min_paragraph_length: int = 10,
        max_paragraph_length: int = 2000,
    ):
        self.min_paragraph_length = min_paragraph_length
        self.max_paragraph_length = max_paragraph_length

    def split(self, doc: Document) -> list[ChunkResult]:
        """按段落切割文档"""
        paragraphs: list[str] = []
        current_para: list[str] = []

        for line in doc.page_content.split("\n"):
            stripped = line.strip()
            if stripped:
                current_para.append(stripped)
            else:
                if current_para:
                    para_text = " ".join(current_para)
                    paragraphs.append(para_text)
                    current_para = []

        if current_para:
            paragraphs.append(" ".join(current_para))

        results: list[ChunkResult] = []
        for i, para in enumerate(paragraphs):
            if len(para) < self.min_paragraph_length:
                continue
            results.append(ChunkResult(
                content=para,
                metadata=ChunkMetadata(
                    source=doc.metadata["source"],
                    chunk_index=i,
                    total_chunks=len(paragraphs),
                    split_strategy="paragraph",
                    char_count=len(para),
                )
            ))

        total = len(results)
        for r in results:
            r.metadata.total_chunks = total

        return results


class HierarchicalSplitter:
    """层级切割器

    先按章节分割，再按字符数/段落进行二级切割，
    适合长文档的结构化切分。
    """

    def __init__(
        self,
        level1_chunk_size: int = 1000,
        level2_chunk_size: int = 300,
        level2_overlap: int = 30,
    ):
        self.level1_chunk_size = level1_chunk_size
        self.level2_chunk_size = level2_chunk_size
        self.level2_overlap = level2_overlap

    def split(self, doc: Document) -> list[ChunkResult]:
        """层级切割文档"""
        lines = doc.page_content.split("\n")

        sections: list[dict] = []
        current_section_lines: list[str] = []
        current_section_title: str | None = None

        chapter_pattern = re.compile(
            r"^第[一二三四五六七八九十百千零〇\d]+[章节条款节]"
        )

        for line in lines:
            stripped = line.strip()
            is_chapter = chapter_pattern.match(stripped) or (
                stripped.startswith("#") and not stripped.startswith("##")
            )

            if is_chapter and current_section_lines:
                sections.append({
                    "title": current_section_title,
                    "content": "\n".join(current_section_lines),
                    "lines": len(current_section_lines),
                })
                current_section_lines = []
                if not stripped.startswith("#"):
                    current_section_title = stripped
                else:
                    current_section_title = stripped.lstrip("#").strip()
            else:
                if stripped:
                    current_section_lines.append(stripped)
                    if current_section_title is None and not stripped.startswith("#"):
                        pass

        if current_section_lines:
            sections.append({
                "title": current_section_title,
                "content": "\n".join(current_section_lines),
                "lines": len(current_section_lines),
            })

        all_chunks: list[ChunkResult] = []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.level2_chunk_size,
            chunk_overlap=self.level2_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；"],
        )

        for sec in sections:
            if len(sec["content"]) <= self.level1_chunk_size:
                if sec["content"].strip():
                    all_chunks.append(ChunkResult(
                        content=sec["content"].strip(),
                        metadata=ChunkMetadata(
                            source=doc.metadata["source"],
                            chunk_index=len(all_chunks),
                            total_chunks=0,
                            split_strategy="hierarchical",
                            chapter=sec["title"],
                            char_count=len(sec["content"]),
                        )
                    ))
            else:
                sub_texts = splitter.split_text(sec["content"])
                for sub in sub_texts:
                    if sub.strip():
                        all_chunks.append(ChunkResult(
                            content=sub.strip(),
                            metadata=ChunkMetadata(
                                source=doc.metadata["source"],
                                chunk_index=len(all_chunks),
                                total_chunks=0,
                                split_strategy="hierarchical",
                                chapter=sec["title"],
                                char_count=len(sub.strip()),
                            )
                        ))

        total = len(all_chunks)
        for r in all_chunks:
            r.metadata.total_chunks = total

        return all_chunks


class TextbookAwareSplitter:
    """教材专用切割器

    专为教材文本设计，保留完整的章节层级结构信息。
    支持以下章节模式：
    - 第X章 / 第X条 / 第X部分（中文/阿拉伯数字）
    - # 一级标题（Markdown）
    - ## 二级标题（Markdown）
    - 1. 2. 3. 有序列表
    - 【X】重点标注
    """

    CHAPTER_PATTERNS = [
        r"^#{1}\s+",
        r"^第[一二三四五六七八九十百千零〇\d]+[章部分篇卷]",
        r"^#{2,6}\s+",
        r"^【[^】]+】\s*",
        r"^[零一二三四五六七八九十百千零〇\d]+[、.．]\s+",
        r"^\d+\.\s+",
    ]

    SECTION_PATTERNS = [
        r"^#{2,3}\s+",
        r"^第[一二三四五六七八九十百千零〇\d]+节",
        r"^[零一二三四五六七八九十百千零〇\d]+[、.．]\s+",
        r"^\d+\.\d+\s+",
    ]

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 80,
        min_chunk_size: int = 50,
        book_id: str | None = None,
        book_title: str | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.book_id = book_id
        self.book_title = book_title

    def _is_chapter_header(self, line: str) -> bool:
        stripped = line.strip()
        for pattern in self.CHAPTER_PATTERNS:
            if re.match(pattern, stripped):
                return True
        return False

    def _is_section_header(self, line: str) -> bool:
        stripped = line.strip()
        for pattern in self.SECTION_PATTERNS:
            if re.match(pattern, stripped):
                return True
        return False

    def _extract_heading(self, line: str) -> tuple[str | None, int]:
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped.lstrip("#").strip(), 1
        if stripped.startswith("## "):
            return stripped.lstrip("#").strip(), 2
        if stripped.startswith("### "):
            return stripped.lstrip("#").strip(), 3
        ch_match = re.match(r"^第[一二三四五六七八九十百千零〇\d]+[章部分篇卷]", stripped)
        if ch_match:
            label = re.sub(r"^第[一二三四五六七八九十百千零〇\d]+[章节部分篇卷]?\s*", "", stripped)
            return label.strip(), 1
        sec_match = re.match(r"^第[一二三四五六七八九十百千零〇\d]+节", stripped)
        if sec_match:
            label = re.sub(r"^第[一二三四五六七八九十百千零〇\d]+节\s*", "", stripped)
            return label.strip() if label.strip() else stripped, 2
        return None, 0

    def split(self, doc: Document) -> list[ChunkResult]:
        lines = doc.page_content.split("\n")

        segments: list[dict] = []
        current_chapter: str | None = None
        current_section: str | None = None
        current_level: int = 0
        current_lines: list[str] = []
        line_start = 1

        def flush_segment():
            nonlocal current_lines, line_start
            if not current_lines:
                return
            text = "\n".join(current_lines).strip()
            if text:
                segments.append({
                    "chapter": current_chapter,
                    "section": current_section,
                    "level": current_level,
                    "content": text,
                    "line_start": line_start,
                    "line_end": line_start + len(current_lines) - 1,
                })
            line_start += len(current_lines)
            current_lines = []

        for i, line in enumerate(lines):
            heading_text, level = self._extract_heading(line)
            is_heading = self._is_chapter_header(line) or self._is_section_header(line)

            if is_heading and level > 0:
                flush_segment()
                if level == 1:
                    current_chapter = heading_text
                    current_section = None
                    current_level = 1
                elif level == 2:
                    current_section = heading_text
                    current_level = 2
                else:
                    current_level = max(current_level, level)
                current_lines = [line]
            else:
                current_lines.append(line)

        flush_segment()

        results: list[ChunkResult] = []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，"],
        )

        for seg in segments:
            text = seg["content"]
            if len(text) <= self.chunk_size:
                if len(text.strip()) >= self.min_chunk_size:
                    results.append(ChunkResult(
                        content=text.strip(),
                        metadata=ChunkMetadata(
                            source=doc.metadata["source"],
                            chunk_index=0,
                            total_chunks=0,
                            split_strategy="textbook_aware",
                            chapter=seg["chapter"],
                            section=seg["section"],
                            level=seg["level"],
                            book_id=self.book_id or doc.metadata.get("book_id", ""),
                            book_title=self.book_title or doc.metadata.get("book_title", ""),
                            start_line=seg["line_start"],
                            end_line=seg["line_end"],
                            char_count=len(text.strip()),
                        )
                    ))
            else:
                sub_texts = splitter.split_text(text)
                for sub in sub_texts:
                    if sub.strip() and len(sub.strip()) >= self.min_chunk_size:
                        results.append(ChunkResult(
                            content=sub.strip(),
                            metadata=ChunkMetadata(
                                source=doc.metadata["source"],
                                chunk_index=0,
                                total_chunks=len(sub_texts),
                                split_strategy="textbook_aware",
                                chapter=seg["chapter"],
                                section=seg["section"],
                                level=seg["level"],
                                book_id=self.book_id or doc.metadata.get("book_id", ""),
                                book_title=self.book_title or doc.metadata.get("book_title", ""),
                                start_line=seg["line_start"],
                                end_line=seg["line_end"],
                                char_count=len(sub.strip()),
                            )
                        ))

        total = len(results)
        for i, r in enumerate(results):
            r.metadata.total_chunks = total
            r.metadata.chunk_index = i

        return results


# ============================================================================
# 主处理器
# ============================================================================

SplitStrategy = Annotated[
    Literal["chapter_aware", "paragraph", "hierarchical", "recursive", "textbook_aware"],
    "文档切割策略"
]


class DocumentProcessor:
    """文档处理器

    整合加载和切割功能，提供统一的文档处理接口。
    """

    def __init__(
        self,
        strategy: SplitStrategy = "chapter_aware",
        book_id: str | None = None,
        book_title: str | None = None,
        **split_kwargs,
    ):
        self.strategy = strategy
        self.split_kwargs = split_kwargs
        self.book_id = book_id
        self.book_title = book_title
        self._splitter = self._create_splitter()

    def _create_splitter(self):
        if self.strategy == "textbook_aware":
            return TextbookAwareSplitter(
                book_id=self.book_id,
                book_title=self.book_title,
                **self.split_kwargs,
            )
        elif self.strategy == "chapter_aware":
            return ChapterAwareSplitter(**self.split_kwargs)
        elif self.strategy == "paragraph":
            return ParagraphSplitter(**self.split_kwargs)
        elif self.strategy == "hierarchical":
            return HierarchicalSplitter(**self.split_kwargs)
        elif self.strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.split_kwargs.get("chunk_size", 500),
                chunk_overlap=self.split_kwargs.get("chunk_overlap", 50),
                length_function=len,
                separators=["\n\n", "\n", "。", "！", "？", "；", "，"],
            )
        else:
            raise ValueError(f"未知的切割策略: {self.strategy}")

    def process(self, file_path: str | Path) -> list[ChunkResult]:
        """加载并切割文档"""
        loader = DocumentLoader(file_path)
        doc = loader.load()

        if self.strategy == "recursive":
            sub_texts = self._splitter.split_text(doc.page_content)
            total = len(sub_texts)
            return [
                ChunkResult(
                    content=t.strip(),
                    metadata=ChunkMetadata(
                        source=doc.metadata["source"],
                        chunk_index=i,
                        total_chunks=total,
                        split_strategy=self.strategy,
                        char_count=len(t.strip()),
                    )
                )
                for i, t in enumerate(sub_texts)
                if t.strip()
            ]
        else:
            return self._splitter.split(doc)

    def process_to_langchain_docs(self, file_path: str | Path) -> list[Document]:
        """加载并切割文档，返回 LangChain Document 列表"""
        chunks = self.process(file_path)
        return [c.to_langchain_doc() for c in chunks]

    def process_batch(
        self,
        file_paths: list[str | Path],
    ) -> dict[str, list[ChunkResult]]:
        """批量处理多个文档"""
        results = {}
        for fp in file_paths:
            results[str(fp)] = self.process(fp)
        return results


# ============================================================================
# 工具函数
# ============================================================================

def print_chunk_summary(chunks: list[ChunkResult]) -> None:
    """打印切割结果摘要"""
    if not chunks:
        print("没有切割块")
        return

    total_chars = sum(c.metadata.char_count for c in chunks)
    chapters = {c.metadata.chapter for c in chunks if c.metadata.chapter}

    print(f"\n{'='*60}")
    print(f"切割结果摘要")
    print(f"{'='*60}")
    print(f"  总块数    : {len(chunks)}")
    print(f"  总字符数  : {total_chars}")
    print(f"  涉及章节  : {len(chapters)}")
    print(f"  切割策略  : {chunks[0].metadata.split_strategy}")
    print(f"{'='*60}\n")

    for i, chunk in enumerate(chunks):
        meta = chunk.metadata
        preview = chunk.content[:80].replace("\n", " ")
        if len(chunk.content) > 80:
            preview += "..."

        chapter_str = f"[{meta.chapter}]" if meta.chapter else ""
        print(f"  块 {meta.chunk_index + 1}/{meta.total_chunks} {chapter_str}")
        print(f"  字符数: {meta.char_count}")
        print(f"  预览: {preview}")
        print()


def export_chunks_to_json(chunks: list[ChunkResult], output_path: str | Path) -> None:
    """导出切割结果为 JSON"""
    import json

    data = [
        {
            "content": c.content,
            "metadata": c.metadata.to_dict(),
        }
        for c in chunks
    ]

    Path(output_path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"已导出 {len(chunks)} 个块到 {output_path}")

"""Heading-aware markdown chunking that never splits a code block."""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_LINE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class TextChunk:
    heading_path: str
    text: str


@dataclass
class _Section:
    path: list[str]
    heading: str
    lines: list[str]


def chunk_markdown(text: str, max_chars: int = 1500, overlap: int = 1) -> list[TextChunk]:
    """Split by headings, then pack each section's blocks into chunks of at most `max_chars`.

    A single block longer than `max_chars` (typically a code block) becomes its own chunk.
    `overlap` is the number of trailing blocks repeated at the start of the next chunk.
    """
    chunks: list[TextChunk] = []
    for section in _sections(text):
        blocks = _blocks(section.lines)
        if not blocks:
            continue
        path = " > ".join(section.path)
        for chunk_text in _pack(
            [section.heading, *blocks] if section.heading else blocks, max_chars, overlap
        ):
            chunks.append(TextChunk(heading_path=path, text=chunk_text))
    return chunks


def _sections(text: str) -> list[_Section]:
    sections = [_Section(path=[], heading="", lines=[])]
    stack: list[tuple[int, str]] = []
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING_LINE.match(line)
        if match:
            level, title = len(match.group(1)), match.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            sections.append(_Section(path=[t for _, t in stack], heading=line.strip(), lines=[]))
        else:
            sections[-1].lines.append(line)
    return sections


def _blocks(lines: list[str]) -> list[str]:
    """Paragraphs separated by blank lines; a fenced code block is always one block."""
    blocks: list[str] = []
    current: list[str] = []
    in_code = False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and not line.strip() and not line.lstrip().startswith("```"):
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [block for block in blocks if block]


def _pack(blocks: list[str], max_chars: int, overlap: int) -> list[str]:
    chunks: list[list[str]] = []
    current: list[str] = []
    for block in blocks:
        heading_only = len(current) == 1 and current[0].startswith("#")
        if current and not heading_only and _size(current + [block]) > max_chars:
            chunks.append(current)
            carried = current[-overlap:] if overlap else []
            current = carried if _size(carried + [block]) <= max_chars else []
        current.append(block)
    if current:
        chunks.append(current)
    return ["\n\n".join(chunk) for chunk in chunks]


def _size(blocks: list[str]) -> int:
    return sum(len(block) for block in blocks) + 2 * max(len(blocks) - 1, 0)

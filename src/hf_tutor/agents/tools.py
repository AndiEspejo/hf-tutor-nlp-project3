"""Retrieval tools for the Socratic tutor agent."""

from __future__ import annotations

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool

from hf_tutor.agents.interfaces import TutorContext
from hf_tutor.corpus.index import CourseIndex, SearchHit

EXCERPT_CHARS = 800
NO_HITS = "No matching course material found."
NO_POSITION = "No earlier lessons: the current topic is not placed in the curriculum yet."


def format_hits(hits: list[SearchHit]) -> str:
    if not hits:
        return NO_HITS
    blocks = []
    for hit in hits:
        chunk = hit.chunk
        blocks.append(f"[{chunk.section_title}] ({chunk.course}) {chunk.url}\n{chunk.text[:EXCERPT_CHARS]}")
    return "\n\n".join(blocks)


def make_course_tools(index: CourseIndex) -> list[BaseTool]:
    @tool
    def search_course(query: str, course: str | None = None) -> str:
        """Search the Hugging Face course material. `course` may be "llm-course" or "agents-course".
        Returns excerpts with their section title and lesson URL."""
        return format_hits(index.search(query, k=4, course=course))

    @tool
    def search_earlier_lessons(query: str, runtime: ToolRuntime[TutorContext]) -> str:
        """Search only lessons that come before the topic the student is studying now, to find
        prerequisite material. Returns excerpts with their section title and lesson URL."""
        position = runtime.context.topic_position if runtime.context else None
        if position is None:
            return NO_POSITION
        return format_hits(index.search(query, k=4, before_position=position))

    return [search_course, search_earlier_lessons]

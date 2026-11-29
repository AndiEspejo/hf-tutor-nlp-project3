"""Tools de recuperación para el agente tutor socrático."""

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
        """Busca en el material del curso de Hugging Face. `course` puede ser "llm-course" o "agents-course".
        Devuelve extractos con el título de sección y la URL de la lección."""
        return format_hits(index.search(query, k=4, course=course))

    @tool
    def search_earlier_lessons(query: str, runtime: ToolRuntime[TutorContext]) -> str:
        """Busca solo lecciones anteriores al tema que el estudiante está estudiando ahora, para hallar
        material prerrequisito. Devuelve extractos con el título de sección y la URL de la lección."""
        position = runtime.context.topic_position if runtime.context else None
        if position is None:
            return NO_POSITION
        return format_hits(index.search(query, k=4, before_position=position))

    return [search_course, search_earlier_lessons]

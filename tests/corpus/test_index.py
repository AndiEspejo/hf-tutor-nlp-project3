from pathlib import Path

import pytest

from hf_tutor.corpus.index import Chunk, CourseIndex
from tests.fakes import HashingEmbedder


def make_chunk(local: str, text: str, course: str = "agents-course", position: int = 10_000) -> Chunk:
    return Chunk(
        id=f"{course}:{local}:0",
        course=course,
        unit_title="Unit",
        section_title=local,
        local=local,
        url=f"https://huggingface.co/learn/{course}/{local}",
        curriculum_position=position,
        heading_path=local,
        text=text,
    )


CHUNKS = [
    make_chunk("chapter1/4", "attention mechanism inside transformer models", "llm-course", 4),
    make_chunk("chapter6/2", "tokenizers split text into tokens byte pair encoding", "llm-course", 60),
    make_chunk(
        "unit1/tools", "tools are functions an agent can call like a calculator", "agents-course", 10_005
    ),
    make_chunk("unit1/thoughts", "react agents think then act then observe", "agents-course", 10_008),
    make_chunk("unit2/tools-deep", "agent tools calculator search tools schema", "agents-course", 10_030),
]


@pytest.fixture()
def index(tmp_path: Path) -> CourseIndex:
    course_index = CourseIndex(tmp_path / "chroma", HashingEmbedder())
    course_index.rebuild(CHUNKS)
    return course_index


def test_search_ranks_the_most_relevant_chunk_first(index: CourseIndex) -> None:
    hits = index.search("how does the attention mechanism work in transformer models", k=3)

    assert hits[0].chunk.local == "chapter1/4"
    assert hits[0].chunk == CHUNKS[0]
    assert hits[0].score > hits[1].score


def test_search_filters_by_course(index: CourseIndex) -> None:
    hits = index.search("tools calculator", k=5, course="llm-course")

    assert {hit.chunk.course for hit in hits} == {"llm-course"}


def test_search_filters_to_material_before_a_curriculum_position(index: CourseIndex) -> None:
    hits = index.search("agent tools calculator", k=5, before_position=10_030)

    assert all(hit.chunk.curriculum_position < 10_030 for hit in hits)
    assert hits[0].chunk.local == "unit1/tools"


def test_search_lessons_returns_one_hit_per_lesson(tmp_path: Path) -> None:
    course_index = CourseIndex(tmp_path / "chroma", HashingEmbedder())
    duplicate = make_chunk("unit1/tools", "tools calculator functions again", "agents-course", 10_005)
    course_index.rebuild([*CHUNKS, Chunk(**{**duplicate.__dict__, "id": "agents-course:unit1/tools:1"})])

    hits = course_index.search_lessons("tools calculator", k=5)

    locals_ = [hit.chunk.local for hit in hits]
    assert len(locals_) == len(set(locals_))
    assert "unit1/tools" in locals_


def test_rebuild_replaces_previous_content_and_persists(tmp_path: Path) -> None:
    first = CourseIndex(tmp_path / "chroma", HashingEmbedder())
    first.rebuild(CHUNKS)
    first.rebuild(CHUNKS[:2])

    reopened = CourseIndex(tmp_path / "chroma", HashingEmbedder())

    assert reopened.count() == 2
    assert {hit.chunk.local for hit in reopened.search("anything", k=5)} == {"chapter1/4", "chapter6/2"}


def test_search_on_empty_index_returns_no_hits(tmp_path: Path) -> None:
    assert CourseIndex(tmp_path / "chroma", HashingEmbedder()).search("attention") == []

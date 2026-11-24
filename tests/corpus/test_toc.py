from pathlib import Path

from hf_tutor.corpus.sources import COURSES
from hf_tutor.corpus.toc import parse_toctree

TOCTREE = """\
- title: Unit 0. Welcome to the course
  sections:
  - local: unit0/introduction
    title: Welcome to the course 🤗
- title: Live 1. How the course works and Q&A
  sections:
  - local: communication/live1
    title: Live 1. How the course works and Q&A
- title: Unit 1. Introduction to Agents
  sections:
  - local: unit1/introduction
    title: Introduction
  - local: unit1/what-are-agents
    title: What is an Agent?
  - local: unit1/quiz1
    title: Quick Quiz 1
- title: Course Events
  sections:
  - local: events/1
    title: Course launch
"""


def write_toctree(tmp_path: Path) -> Path:
    path = tmp_path / "_toctree.yml"
    path.write_text(TOCTREE, encoding="utf-8")
    return path


def test_parse_toctree_keeps_course_order_and_skips_live_and_event_pages(tmp_path: Path) -> None:
    lessons = parse_toctree(write_toctree(tmp_path), COURSES["agents-course"])

    assert [lesson.local for lesson in lessons] == [
        "unit0/introduction",
        "unit1/introduction",
        "unit1/what-are-agents",
        "unit1/quiz1",
    ]
    assert [lesson.order for lesson in lessons] == [0, 1, 2, 3]


def test_parse_toctree_fills_unit_section_and_url(tmp_path: Path) -> None:
    lesson = parse_toctree(write_toctree(tmp_path), COURSES["agents-course"])[2]

    assert lesson.course == "agents-course"
    assert lesson.unit_title == "Unit 1. Introduction to Agents"
    assert lesson.section_title == "What is an Agent?"
    assert lesson.url == "https://huggingface.co/learn/agents-course/unit1/what-are-agents"


def test_curriculum_position_places_llm_course_before_agents_course(tmp_path: Path) -> None:
    agents_first = parse_toctree(write_toctree(tmp_path), COURSES["agents-course"])[0]
    llm_last = parse_toctree(write_toctree(tmp_path), COURSES["llm-course"])[-1]

    assert llm_last.curriculum_position < agents_first.curriculum_position
    assert llm_last.url == "https://huggingface.co/learn/llm-course/unit1/quiz1"

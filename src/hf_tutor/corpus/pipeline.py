"""Ingesta de punta a punta: descarga los cursos, construye chunks y quizzes, escribe catálogos, indexa."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from hf_tutor.config import Settings
from hf_tutor.corpus.chunking import chunk_markdown
from hf_tutor.corpus.embeddings import Embedder
from hf_tutor.corpus.index import Chunk, CourseIndex
from hf_tutor.corpus.mdx import QuizQuestion, clean_mdx, parse_quiz
from hf_tutor.corpus.sources import COURSES, CourseSource, fetch_course
from hf_tutor.corpus.toc import Lesson, parse_toctree


@dataclass(frozen=True)
class QuizItem:
    id: str
    course: str
    local: str
    url: str
    unit_title: str
    section_title: str
    curriculum_position: int
    question: QuizQuestion

    def to_record(self) -> dict:
        record = {k: v for k, v in asdict(self).items() if k != "question"}
        record["question"] = self.question.question
        record["choices"] = [asdict(choice) for choice in self.question.choices]
        return record


@dataclass
class Corpus:
    lessons: list[Lesson] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    quizzes: list[QuizItem] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class IngestReport:
    lessons: int
    chunks: int
    quizzes: int
    missing: list[str]


def build_corpus(roots: dict[str, Path], max_chars: int = 1500) -> Corpus:
    """Parsea cada raíz de curso (su `_toctree.yml` y páginas) en lecciones, chunks y quizzes."""
    corpus = Corpus()
    for course_id, root in roots.items():
        corpus.lessons.extend(parse_toctree(root / "_toctree.yml", COURSES[course_id]))
    corpus.lessons.sort(key=lambda lesson: lesson.curriculum_position)

    for lesson in corpus.lessons:
        page = _page_path(roots[lesson.course], lesson.local)
        if page is None:
            corpus.missing.append(f"{lesson.course}:{lesson.local}")
            continue
        raw = page.read_text(encoding="utf-8")
        questions = parse_quiz(raw)
        if questions:
            corpus.quizzes.extend(_quiz_item(lesson, i, q) for i, q in enumerate(questions))
            continue
        for i, piece in enumerate(chunk_markdown(clean_mdx(raw), max_chars=max_chars)):
            corpus.chunks.append(
                Chunk(
                    id=f"{lesson.course}:{lesson.local}:{i}",
                    course=lesson.course,
                    unit_title=lesson.unit_title,
                    section_title=lesson.section_title,
                    local=lesson.local,
                    url=lesson.url,
                    curriculum_position=lesson.curriculum_position,
                    heading_path=piece.heading_path,
                    text=piece.text,
                )
            )
    return corpus


def run_ingest(
    settings: Settings,
    embedder: Embedder,
    fetch: Callable[[CourseSource, Path], Path] = fetch_course,
) -> IngestReport:
    raw_dir = settings.data_dir / "raw"
    roots = {course_id: fetch(source, raw_dir) for course_id, source in COURSES.items()}
    corpus = build_corpus(roots)

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "lessons.json").write_text(
        json.dumps([asdict(lesson) for lesson in corpus.lessons], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (settings.data_dir / "quizzes.jsonl").write_text(
        "".join(json.dumps(q.to_record(), ensure_ascii=False) + "\n" for q in corpus.quizzes),
        encoding="utf-8",
    )
    indexed = CourseIndex(settings.chroma_dir, embedder).rebuild(corpus.chunks)
    return IngestReport(
        lessons=len(corpus.lessons), chunks=indexed, quizzes=len(corpus.quizzes), missing=corpus.missing
    )


def _page_path(root: Path, local: str) -> Path | None:
    for suffix in (".mdx", ".md"):
        candidate = root / f"{local}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _quiz_item(lesson: Lesson, index: int, question: QuizQuestion) -> QuizItem:
    return QuizItem(
        id=f"{lesson.course}:{lesson.local}:{index}",
        course=lesson.course,
        local=lesson.local,
        url=lesson.url,
        unit_title=lesson.unit_title,
        section_title=lesson.section_title,
        curriculum_position=lesson.curriculum_position,
        question=question,
    )

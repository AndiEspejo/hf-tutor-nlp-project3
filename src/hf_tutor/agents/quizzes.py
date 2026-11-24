"""Gold quiz questions extracted from the course pages (data/quizzes.jsonl)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hf_tutor.corpus.mdx import QuizChoice


@dataclass(frozen=True)
class Quiz:
    id: str
    course: str
    local: str
    url: str
    unit_title: str
    section_title: str
    curriculum_position: int
    question: str
    choices: tuple[QuizChoice, ...]

    @property
    def correct_indices(self) -> list[int]:
        return [i for i, choice in enumerate(self.choices) if choice.correct]

    @classmethod
    def from_record(cls, record: dict) -> Quiz:
        fields = {k: v for k, v in record.items() if k != "choices"}
        return cls(**fields, choices=tuple(QuizChoice(**choice) for choice in record["choices"]))


class QuizBank:
    def __init__(self, items: list[Quiz]) -> None:
        self.items = sorted(items, key=lambda q: (q.curriculum_position, q.id))

    @classmethod
    def load(cls, path: Path) -> QuizBank:
        """Read the pipeline's JSONL; a missing file gives an empty bank."""
        if not path.exists():
            return cls([])
        lines = path.read_text(encoding="utf-8").splitlines()
        return cls([Quiz.from_record(json.loads(line)) for line in lines if line.strip()])

    def pick(self, position: int | None, exclude: set[str]) -> Quiz | None:
        """The unasked quiz nearest to `position` (the first one without a position)."""
        pool = [q for q in self.items if q.id not in exclude] or self.items
        if not pool:
            return None
        if position is None:
            return pool[0]
        return min(pool, key=lambda q: abs(q.curriculum_position - position))

    def to_exam(self, quiz: Quiz, topic: str) -> dict:
        return {
            "quiz_id": quiz.id,
            "question": quiz.question,
            "choices": [{"text": c.text, "explain": c.explain} for c in quiz.choices],
            "correct": quiz.correct_indices,
            "url": quiz.url,
            "topic": topic,
            "awaiting_answer": True,
        }

import json
from pathlib import Path

import pytest

from hf_tutor.agents.analytics import AnalyticsStore
from hf_tutor.agents.quizzes import QuizBank
from hf_tutor.corpus.index import Chunk, CourseIndex
from hf_tutor.corpus.mdx import QuizChoice, QuizQuestion
from hf_tutor.corpus.pipeline import QuizItem
from tests.fakes import HashingEmbedder


def make_chunk(local: str, title: str, text: str, course: str, position: int) -> Chunk:
    return Chunk(
        id=f"{course}:{local}:0",
        course=course,
        unit_title="Unit",
        section_title=title,
        local=local,
        url=f"https://huggingface.co/learn/{course}/{local}",
        curriculum_position=position,
        heading_path=title,
        text=text,
    )


CHUNKS = [
    make_chunk(
        "chapter1/4",
        "How transformers work",
        "attention mechanism inside transformer models",
        "llm-course",
        4,
    ),
    make_chunk(
        "chapter2/5", "Tokenizers", "tokenizers split text into tokens byte pair encoding", "llm-course", 25
    ),
    make_chunk(
        "unit1/tools",
        "What are tools",
        "tools are functions an agent can call like a calculator",
        "agents-course",
        10_005,
    ),
    make_chunk(
        "unit1/thoughts",
        "Thought Action Observation",
        "react agents think then act then observe",
        "agents-course",
        10_008,
    ),
    make_chunk(
        "unit2/tools-deep",
        "Tool schemas",
        "agent tools calculator search tools schema",
        "agents-course",
        10_030,
    ),
]


def make_quiz(
    local: str, position: int, question: str, choices: list[tuple[str, str, bool]], course: str = "llm-course"
) -> QuizItem:
    return QuizItem(
        id=f"{course}:{local}:0",
        course=course,
        local=local,
        url=f"https://huggingface.co/learn/{course}/{local}",
        unit_title=f"Unit of {local}",
        section_title="Quick quiz",
        curriculum_position=position,
        question=QuizQuestion(
            question=question,
            choices=tuple(QuizChoice(text=t, explain=e, correct=c) for t, e, c in choices),
        ),
    )


QUIZZES = [
    make_quiz(
        "chapter1/7",
        7,
        "What does the attention mechanism do?",
        [
            ("Compresses the vocabulary", "Attention does not touch the vocabulary.", False),
            (
                "Weighs how relevant each token is to the others",
                "Right: attention scores token relevance.",
                True,
            ),
            ("Stores the weights on disk", "Storage is unrelated to attention.", False),
        ],
    ),
    make_quiz(
        "chapter2/9",
        27,
        "Which of these are tokenization steps?",
        [
            ("Normalization", "Normalization cleans the text first.", True),
            ("Training the optimizer", "That is part of training, not tokenization.", False),
            ("Pre-tokenization", "Splitting into words happens before the model.", True),
        ],
    ),
    make_quiz(
        "unit1/quiz",
        10_010,
        "What does an agent do with a tool?",
        [
            ("Calls it", "An agent calls tools to act.", True),
            ("Deletes it", "Tools are not deleted.", False),
        ],
        course="agents-course",
    ),
]


@pytest.fixture()
def index(tmp_path: Path) -> CourseIndex:
    course_index = CourseIndex(tmp_path / "chroma", HashingEmbedder())
    course_index.rebuild(CHUNKS)
    return course_index


@pytest.fixture()
def quiz_path(tmp_path: Path) -> Path:
    path = tmp_path / "quizzes.jsonl"
    path.write_text("\n".join(json.dumps(q.to_record()) for q in QUIZZES) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def quizzes(quiz_path: Path) -> QuizBank:
    return QuizBank.load(quiz_path)


@pytest.fixture()
def store(tmp_path: Path) -> AnalyticsStore:
    return AnalyticsStore(tmp_path / "analytics.sqlite")

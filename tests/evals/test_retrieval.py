import csv
import json
from pathlib import Path

import pytest

from hf_tutor.config import Settings
from hf_tutor.corpus.index import CourseIndex
from hf_tutor.corpus.pipeline import build_corpus
from hf_tutor.evals.retrieval import EvalError, RetrievalEvalReport, run_retrieval_eval, sanitize_model_name
from tests.corpus.test_pipeline import (
    AGENTS_TOC,
    LLM_TOC,
    TOOLS_PAGE,
    TRANSFORMERS_PAGE,
)
from tests.fakes import HashingEmbedder

AGENTS_UNIT = "Unit 1. Introduction to Agents"
EMPTY_UNIT = "9. A unit without indexed chunks"
LLM_UNIT = "1. Transformer models"
OTHER_MODEL = "other/Tiny Model:v2"

# Verificado a mano contra HashingEmbedder: los primeros dos stems recuperan un chunk
# de su propia unidad en rank 1; el tercero nombra una unidad sin chunks, así que nada
# de lo recuperado es relevante.
QUIZZES = [
    (
        "agents-course:unit1/quiz1:0",
        "agents-course",
        AGENTS_UNIT,
        "What is a tool? A function given to the LLM",
    ),
    ("llm-course:chapter1/7:0", "llm-course", LLM_UNIT, "How does attention work in Transformers?"),
    ("llm-course:chapter1/7:1", "llm-course", EMPTY_UNIT, "What is a calculator tool function?"),
]


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.documents_embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)


def write_raw_data(data_dir: Path) -> None:
    agents = data_dir / "raw" / "agents-course" / "units" / "en"
    llm = data_dir / "raw" / "llm-course" / "chapters" / "en"
    (agents / "unit1").mkdir(parents=True)
    (llm / "chapter1").mkdir(parents=True)
    (agents / "_toctree.yml").write_text(AGENTS_TOC, encoding="utf-8")
    (agents / "unit1" / "tools.mdx").write_text(TOOLS_PAGE, encoding="utf-8")
    (agents / "unit1" / "quiz1.mdx").write_text("# Quick Quiz 1\n", encoding="utf-8")
    (llm / "_toctree.yml").write_text(LLM_TOC, encoding="utf-8")
    (llm / "chapter1" / "4.md").write_text(TRANSFORMERS_PAGE, encoding="utf-8")


def write_quizzes(data_dir: Path) -> None:
    records = [
        {
            "id": quiz_id,
            "course": course,
            "local": "x",
            "url": "u",
            "unit_title": unit,
            "section_title": "Quiz",
            "curriculum_position": 9,
            "question": question,
            "choices": [{"text": "NOT-IN-THE-QUERY", "explain": "", "correct": True}],
        }
        for quiz_id, course, unit, question in QUIZZES
    ]
    (data_dir / "quizzes.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_raw_data(data_dir)
    write_quizzes(data_dir)
    return Settings(openrouter_api_key="", data_dir=data_dir, embedding_model="main-model")


def build_main_index(settings: Settings) -> None:
    roots = {
        "agents-course": settings.data_dir / "raw" / "agents-course" / "units" / "en",
        "llm-course": settings.data_dir / "raw" / "llm-course" / "chapters" / "en",
    }
    CourseIndex(settings.chroma_dir, HashingEmbedder()).rebuild(build_corpus(roots).chunks)


def run(settings: Settings, tmp_path: Path, model: str | None = None, k: int = 3, embedder=None):
    return run_retrieval_eval(
        settings,
        lambda name: embedder or HashingEmbedder(),
        model=model,
        k=k,
        results_dir=tmp_path / "results",
    )


def test_sanitize_model_name_keeps_a_filesystem_safe_name() -> None:
    assert sanitize_model_name("intfloat/multilingual-e5-small") == "intfloat-multilingual-e5-small"
    assert sanitize_model_name(OTHER_MODEL) == "other-Tiny-Model-v2"


def test_configured_model_is_evaluated_on_the_main_index_and_written_to_json(
    settings: Settings, tmp_path: Path
) -> None:
    build_main_index(settings)

    report = run(settings, tmp_path, k=3)

    assert isinstance(report, RetrievalEvalReport)
    path = tmp_path / "results" / "retrieval-main-model.json"
    assert report.json_path == path
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["model"] == "main-model"
    assert data["k"] == 3
    assert data["dataset_size"] == 3
    assert data["timestamp"]
    assert data["ks"] == [1, 3, 5]
    overall = data["metrics"]["overall"]
    assert overall["queries"] == 3
    # Las primeras dos consultas pegan en su propia unidad en rank 1; la tercera nunca lo hace.
    assert overall["at_k"]["1"]["hit"] == pytest.approx(2 / 3)
    assert overall["at_k"]["1"]["mrr"] == pytest.approx(2 / 3)
    assert overall["at_k"]["3"]["zero_hit_queries"] == 1
    assert set(data["metrics"]["per_course"]) == {"agents-course", "llm-course"}
    assert data["metrics"]["per_course"]["agents-course"]["at_k"]["1"]["hit"] == 1.0
    assert data["metrics"]["per_course"]["llm-course"]["queries"] == 2
    assert "unit" in data["relevance"].lower()


def test_extra_k_is_added_to_the_cutoffs(settings: Settings, tmp_path: Path) -> None:
    build_main_index(settings)

    report = run(settings, tmp_path, k=4)

    assert report.ks == [1, 3, 4, 5]
    data = json.loads(report.json_path.read_text(encoding="utf-8"))
    assert data["ks"] == [1, 3, 4, 5]
    assert set(data["metrics"]["overall"]["at_k"]) == {"1", "3", "4", "5"}


def test_errors_csv_has_one_row_per_quiz_with_rank_and_top3(settings: Settings, tmp_path: Path) -> None:
    build_main_index(settings)

    report = run(settings, tmp_path)

    assert report.errors_path == tmp_path / "results" / "retrieval-main-model-errors.csv"
    with report.errors_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["quiz_id", "course", "unit", "question", "first_relevant_rank", "top3"]
    assert [row["quiz_id"] for row in rows] == [quiz[0] for quiz in QUIZZES]
    assert rows[0]["course"] == "agents-course"
    assert rows[0]["unit"] == AGENTS_UNIT
    assert rows[0]["question"] == QUIZZES[0][3]
    assert rows[0]["first_relevant_rank"] == "1"
    assert rows[2]["first_relevant_rank"] == ""
    top3 = rows[0]["top3"].split(" | ")
    assert len(top3) == 3
    assert top3[0].startswith("agents-course:unit1/tools=")
    assert float(top3[0].split("=")[1]) > 0


def test_query_is_the_question_stem_without_the_answer_choices(settings: Settings, tmp_path: Path) -> None:
    build_main_index(settings)
    seen: list[str] = []

    class Spy(HashingEmbedder):
        def embed_query(self, text: str) -> list[float]:
            seen.append(text)
            return super().embed_query(text)

    run(settings, tmp_path, embedder=Spy())

    assert seen == [quiz[3] for quiz in QUIZZES]


def test_other_model_builds_a_separate_index_and_leaves_the_main_one_alone(
    settings: Settings, tmp_path: Path
) -> None:
    build_main_index(settings)
    main_before = CourseIndex(settings.chroma_dir, HashingEmbedder()).search("tool", k=10)

    report = run(settings, tmp_path, model=OTHER_MODEL)

    eval_index = settings.data_dir / "eval_indexes" / "other-Tiny-Model-v2"
    assert eval_index.is_dir()
    assert CourseIndex(eval_index, HashingEmbedder()).count() == 3
    main_after = CourseIndex(settings.chroma_dir, HashingEmbedder()).search("tool", k=10)
    assert [(h.chunk.id, h.score) for h in main_after] == [(h.chunk.id, h.score) for h in main_before]
    assert report.model == OTHER_MODEL
    assert report.json_path.name == "retrieval-other-Tiny-Model-v2.json"
    assert report.errors_path.name == "retrieval-other-Tiny-Model-v2-errors.csv"


def test_other_model_needs_no_main_index(settings: Settings, tmp_path: Path) -> None:
    run(settings, tmp_path, model=OTHER_MODEL)

    assert not settings.chroma_dir.exists()


def test_existing_eval_index_is_reused(settings: Settings, tmp_path: Path) -> None:
    first = CountingEmbedder()
    run(settings, tmp_path, model=OTHER_MODEL, embedder=first)
    assert first.documents_embedded == 3

    second = CountingEmbedder()
    report = run(settings, tmp_path, model=OTHER_MODEL, embedder=second)

    assert second.documents_embedded == 0
    assert report.metrics["overall"]["queries"] == 3


def test_model_equal_to_the_configured_one_uses_the_main_index(settings: Settings, tmp_path: Path) -> None:
    build_main_index(settings)

    run(settings, tmp_path, model="main-model")

    assert not (settings.data_dir / "eval_indexes").exists()


def test_missing_quizzes_file_is_a_clear_error(settings: Settings, tmp_path: Path) -> None:
    (settings.data_dir / "quizzes.jsonl").unlink()

    with pytest.raises(EvalError, match=r"quizzes\.jsonl not found.*hf-tutor ingest"):
        run(settings, tmp_path)


def test_empty_main_index_is_a_clear_error(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(EvalError, match=r"course index is empty.*hf-tutor ingest"):
        run(settings, tmp_path)

    assert not (tmp_path / "results").exists()


def test_other_model_without_raw_data_is_a_clear_error(settings: Settings, tmp_path: Path) -> None:
    (settings.data_dir / "raw" / "llm-course" / "chapters" / "en" / "_toctree.yml").unlink()

    with pytest.raises(EvalError, match=r"raw course data.*hf-tutor ingest"):
        run(settings, tmp_path, model=OTHER_MODEL)

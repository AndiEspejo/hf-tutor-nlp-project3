"""Evaluación de recuperación: preguntas de quiz como consultas, relevancia a nivel de unidad, sin LLM.

La relevancia es aproximada: un chunk recuperado cuenta como relevante cuando pertenece al curso y la
unidad del quiz. Las páginas de quiz no están indexadas, así que un hit siempre es contenido de la
unidad para la que se escribió la pregunta.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hf_tutor.config import Settings
from hf_tutor.corpus.embeddings import Embedder
from hf_tutor.corpus.index import CourseIndex, SearchHit
from hf_tutor.corpus.pipeline import build_corpus
from hf_tutor.corpus.sources import COURSES
from hf_tutor.evals.metrics import (
    QueryOutcome,
    first_relevant_rank,
    summarize,
    summarize_by_course,
)

DEFAULT_KS = (1, 3, 5)
RELEVANCE_NOTE = (
    "Approximate: a retrieved chunk is relevant when it has the quiz's course and unit_title "
    "(quiz pages are not indexed)."
)
ERRORS_HEADER = ["quiz_id", "course", "unit", "question", "first_relevant_rank", "top3"]


class EvalError(RuntimeError):
    """Se lanza cuando la evaluación no puede correr porque faltan sus entradas."""


@dataclass(frozen=True)
class RetrievalEvalReport:
    model: str
    k: int
    ks: list[int]
    dataset_size: int
    timestamp: str
    metrics: dict
    json_path: Path
    errors_path: Path


def sanitize_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._]+", "-", model).strip("-")


def run_retrieval_eval(
    settings: Settings,
    embedder_factory: Callable[[str], Embedder],
    model: str | None = None,
    k: int = 5,
    results_dir: Path = Path("evals/results"),
) -> RetrievalEvalReport:
    """Evalúa `model` (por defecto, el configurado) sobre cada pregunta de quiz y escribe
    los archivos de resultado."""
    model = model or settings.embedding_model
    quizzes = _load_quizzes(settings.data_dir / "quizzes.jsonl")
    index = _open_index(settings, model, embedder_factory(model))
    ks = sorted({*DEFAULT_KS, k})

    outcomes: list[QueryOutcome] = []
    rows: list[list[str]] = []
    for quiz in quizzes:
        hits = index.search(quiz["question"], k=max(ks))
        relevant = [_is_relevant(hit, quiz) for hit in hits]
        outcomes.append(QueryOutcome(quiz["id"], quiz["course"], relevant))
        rank = first_relevant_rank(relevant)
        rows.append(
            [
                quiz["id"],
                quiz["course"],
                quiz["unit_title"],
                quiz["question"],
                "" if rank is None else str(rank),
                " | ".join(f"{h.chunk.course}:{h.chunk.local}={h.score:.4f}" for h in hits[:3]),
            ]
        )

    stem = f"retrieval-{sanitize_model_name(model)}"
    report = RetrievalEvalReport(
        model=model,
        k=k,
        ks=ks,
        dataset_size=len(quizzes),
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        metrics={"overall": summarize(outcomes, ks), "per_course": summarize_by_course(outcomes, ks)},
        json_path=results_dir / f"{stem}.json",
        errors_path=results_dir / f"{stem}-errors.csv",
    )
    _write_results(report, rows)
    return report


def format_report(report: RetrievalEvalReport) -> str:
    """Tablas de métricas en texto plano: general y por curso, una fila por cutoff."""
    lines = [f"Retrieval eval: {report.model} ({report.dataset_size} quiz questions)"]
    sections = [("overall", report.metrics["overall"]), *report.metrics["per_course"].items()]
    for name, summary in sections:
        lines += ["", f"{name} ({summary['queries']} queries)", "  k   hit@k   MRR@k   P@k     zero-hit"]
        for k, values in summary["at_k"].items():
            lines.append(
                f"  {k:<3} {values['hit']:.3f}   {values['mrr']:.3f}   {values['precision']:.3f}   "
                f"{values['zero_hit_queries']}"
            )
    return "\n".join(lines)


def _is_relevant(hit: SearchHit, quiz: dict) -> bool:
    return hit.chunk.course == quiz["course"] and hit.chunk.unit_title == quiz["unit_title"]


def _load_quizzes(path: Path) -> list[dict]:
    if not path.is_file():
        raise EvalError(f"{path} not found; run `hf-tutor ingest` first")
    quizzes = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not quizzes:
        raise EvalError(f"{path} has no quiz questions; run `hf-tutor ingest` first")
    return quizzes


def _open_index(settings: Settings, model: str, embedder: Embedder) -> CourseIndex:
    if model == settings.embedding_model:
        index = CourseIndex(settings.chroma_dir, embedder)
        if index.count() == 0:
            raise EvalError("the course index is empty; run `hf-tutor ingest` first")
        return index

    eval_dir = settings.data_dir / "eval_indexes" / sanitize_model_name(model)
    if eval_dir.is_dir():
        index = CourseIndex(eval_dir, embedder)
        if index.count() > 0:
            return index
    roots = _raw_roots(settings.data_dir / "raw")
    index = CourseIndex(eval_dir, embedder)
    index.rebuild(build_corpus(roots).chunks)
    return index


def _raw_roots(raw_dir: Path) -> dict[str, Path]:
    roots = {course_id: raw_dir / course_id / source.content_dir for course_id, source in COURSES.items()}
    for root in roots.values():
        if not (root / "_toctree.yml").is_file():
            raise EvalError(f"raw course data not found at {root}; run `hf-tutor ingest` first")
    return roots


def _write_results(report: RetrievalEvalReport, rows: list[list[str]]) -> None:
    report.json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": report.model,
        "k": report.k,
        "ks": report.ks,
        "dataset_size": report.dataset_size,
        "timestamp": report.timestamp,
        "relevance": RELEVANCE_NOTE,
        "metrics": report.metrics,
    }
    report.json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with report.errors_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(ERRORS_HEADER)
        writer.writerows(rows)

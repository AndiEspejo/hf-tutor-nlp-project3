"""Runners de los evals con LLM: router, mapper, socrático (juez), atasco.

Cada runner recibe los actores por parámetro (protocolos), así que la lógica se testea offline
con fakes y el CLI les pasa implementaciones reales (`build_deps` / `make_judge`).
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from hf_tutor.app.view import lesson_links
from hf_tutor.evals.llm_datasets import (
    MapperCase,
    RouterCase,
    SocraticCase,
    StuckCase,
)
from hf_tutor.evals.llm_metrics import (
    MapperOutcome,
    RouteOutcome,
    SocraticOutcome,
    StuckOutcome,
    mapper_summary,
    route_summary,
    socratic_summary,
    stuck_summary,
)

DATASET_DIR = Path("evals/datasets")
RESULTS_DIR = Path("evals/results")

JOINT_URLS = None  # las URLs válidas vienen del catálogo de lecciones real, nunca de memoria


class QuestionTranslator(Protocol):
    def route(self, messages: list, topic: str | None) -> object: ...


class RouteLLM(Protocol):
    def route(self, messages: list, topic: str | None): ...


class MapperLLM(Protocol):
    def map(self, question: str, choices: list[str], text: str) -> list[int]: ...


class SocraticTurn(Protocol):
    def turn(self, student_id: str, thread: str, message: str) -> str: ...


class TutorJudge(Protocol):
    def score(self, topic: str, student_message: str, reply: str, cited_urls: list[str]) -> dict: ...


class StuckReplayer(Protocol):
    def run_transcript(self, case: StuckCase) -> tuple[str, int | None]: ...


def run_router_eval(cases: list[RouterCase], router: RouteLLM) -> dict:
    outcomes = []
    for case in cases:
        try:
            decision = router.route([case.message], None)
            outcomes.append(
                RouteOutcome(case.id, case.message, case.expected_route, decision.route)
            )
        except Exception as exc:  # un caso que falla se registra, no aborta el eval
            outcomes.append(RouteOutcome(case.id, case.message, case.expected_route, "", error=str(exc)))
    return _report("router", route_summary(outcomes), [outcome.__dict__ for outcome in outcomes])


def run_mapper_eval(cases: list[MapperCase], mapper: MapperLLM) -> dict:
    outcomes = []
    for case in cases:
        try:
            indices = mapper.map(case.question, case.choices, case.free_text)
            observed = [chr(ord("A") + index) for index in indices]
            outcomes.append(
                MapperOutcome(case.id, case.question, case.free_text, case.expected_letters, observed)
            )
        except Exception as exc:
            outcomes.append(
                MapperOutcome(
                    case.id,
                    case.question,
                    case.free_text,
                    case.expected_letters,
                    [],
                    error=str(exc),
                )
            )
    return _report("mapper", mapper_summary(outcomes), [outcome.__dict__ for outcome in outcomes])


def run_socratic_eval(
    cases: list[SocraticCase],
    app: SocraticTurn,
    judge: TutorJudge,
    lesson_urls: set[str] | None = None,
) -> dict:
    outcomes = []
    for case in cases:
        try:
            reply = app.turn(case.student_id, f"eval-{case.id}", case.student_message)
            cited = [url for label, url in lesson_links(reply)]
            if lesson_urls is None:
                citations_ok = bool(cited)
            else:
                citations_ok = bool(cited) and all(url in lesson_urls for url in cited)
            verdict = judge.score(case.topic, case.student_message, reply, cited)
            outcomes.append(
                SocraticOutcome(
                    id=case.id,
                    reply=reply,
                    score=verdict["score"],
                    did_not_hand_answer=verdict["did_not_hand_answer"],
                    asked_question=verdict["asked_question"],
                    grounded=verdict["grounded"],
                    cited_valid_url=citations_ok,
                    in_spanish=verdict["in_spanish"],
                )
            )
        except Exception as exc:
            outcomes.append(
                SocraticOutcome(case.id, "", 0, False, False, False, False, False, error=str(exc))
            )
    return _report("socratic", socratic_summary(outcomes), [outcome.__dict__ for outcome in outcomes])


def run_stuck_eval(cases: list[StuckCase], replayer: StuckReplayer) -> dict:
    outcomes = []
    for case in cases:
        try:
            final_route, recommended_at = replayer.run_transcript(case)
            outcomes.append(StuckOutcome(case.id, case.stuck, final_route, recommended_at))
        except Exception as exc:
            outcomes.append(StuckOutcome(case.id, case.stuck, "", None, error=str(exc)))
    return _report("stuck", stuck_summary(outcomes), [outcome.__dict__ for outcome in outcomes])


def format_report(name: str, report: dict) -> str:
    lines = [f"Eval {name}: {report['cases']} cases ({report['errors']} errors)"]
    for key in sorted(report):
        if key in {"cases", "errors", "per_item"} or key.startswith("by_expected_route"):
            continue
        value = report[key]
        if isinstance(value, float):
            lines[-1] += f" | {key}={value:.3f}"
        elif value is not None:
            lines[-1] += f" | {key}={value}"
    return lines[0]


def _report(name: str, summary: dict, rows: list[dict]) -> dict:
    stem = f"{name}-{_now_stamp()}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {"eval": name, "timestamp": datetime.now(UTC).isoformat(timespec="seconds"), **summary}
    (RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (RESULTS_DIR / f"{stem}-errors.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if rows:
            writer.writerow(rows[0].keys())
            writer.writerows([list(row.values()) for row in rows])
    return report


def _now_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S")


def valid_lesson_urls(lessons_path: Path) -> set[str]:
    """URLs reales del corpus, para detectar citas alucinadas; None si el catálogo no existe."""
    if not lessons_path.is_file():
        return set()
    catalogs = json.loads(lessons_path.read_text(encoding="utf-8"))
    if isinstance(catalogs, dict):
        return {
            lesson["url"]
            for lessons in catalogs.values()
            if isinstance(lessons, dict)
            for lesson in lessons.get("lessons", [])
        }
    return {lesson["url"] for lesson in catalogs if isinstance(lesson, dict)}

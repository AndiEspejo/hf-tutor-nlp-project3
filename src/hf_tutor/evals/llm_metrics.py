"""Métricas puras de los evals LLM sobre la lista de outcomes por caso."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RouteOutcome:
    id: str
    message: str
    expected: str
    observed: str
    error: str | None = None


def route_summary(outcomes: list[RouteOutcome]) -> dict:
    """Accuracy excluye los casos con error: solo corren los casos evaluables."""
    valid = [outcome for outcome in outcomes if not outcome.error]
    correct = sum(1 for outcome in valid if outcome.observed == outcome.expected)
    per_expected: dict[str, dict[str, int]] = {}
    for outcome in valid:
        row = per_expected.setdefault(outcome.expected, {"cases": 0, "correct": 0})
        row["cases"] += 1
        if outcome.observed == outcome.expected:
            row["correct"] += 1
    return {
        "cases": len(outcomes),
        "errors": len(outcomes) - len(valid),
        "accuracy": correct / len(valid) if valid else 0.0,
        "by_expected_route": {
            route: {"cases": row["cases"], "accuracy": row["correct"] / row["cases"]}
            for route, row in sorted(per_expected.items())
        },
    }


@dataclass(frozen=True)
class MapperOutcome:
    id: str
    question: str
    free_text: str
    expected: list[str]
    observed: list[str]
    error: str | None = None


def mapper_summary(outcomes: list[MapperOutcome]) -> dict:
    """Accuracy estricta (el set de letras completo, sin extras) y exactitud de cada letra (recall)."""
    case_total = len(outcomes)
    case_correct = sum(1 for outcome in outcomes if _letters(outcome.observed) == _letters(outcome.expected))
    expected_letters = sum(len(_letters(outcome.expected)) for outcome in outcomes)
    recalled = sum(
        len(set(_letters(outcome.expected)) & set(_letters(outcome.observed))) for outcome in outcomes
    )
    extras = sum(
        len(set(_letters(outcome.observed)) - set(_letters(outcome.expected))) for outcome in outcomes
    )
    return {
        "cases": case_total,
        "errors": sum(1 for outcome in outcomes if outcome.error),
        "accuracy": case_correct / case_total if case_total else 0.0,
        "letter_recall": recalled / expected_letters if expected_letters else 0.0,
        "extra_letters": extras,
    }


def _letters(values: list[str]) -> list[str]:
    return sorted({value.strip().upper() for value in values if value.strip()})


@dataclass(frozen=True)
class SocraticOutcome:
    id: str
    reply: str
    score: int  # 0-5 en la rúbrica
    did_not_hand_answer: bool
    asked_question: bool
    grounded: bool
    cited_valid_url: bool
    in_spanish: bool
    error: str | None = None


def socratic_summary(outcomes: list[SocraticOutcome]) -> dict:
    """Score medio de la rúbrica y desglose por criterio; faithfulness = grounded + citas válidas."""
    total = len(outcomes)
    scored = [outcome for outcome in outcomes if not outcome.error]
    per_criterion = {
        "did_not_hand_answer": sum(o.did_not_hand_answer for o in scored) / max(len(scored), 1),
        "asked_question": sum(o.asked_question for o in scored) / max(len(scored), 1),
        "grounded": sum(o.grounded for o in scored) / max(len(scored), 1),
        "cited_valid_url": sum(o.cited_valid_url for o in scored) / max(len(scored), 1),
        "in_spanish": sum(o.in_spanish for o in scored) / max(len(scored), 1),
    }
    faithful = sum(
        1 for o in scored if o.grounded and o.cited_valid_url
    ) / max(len(scored), 1)
    return {
        "cases": total,
        "errors": sum(1 for outcome in outcomes if outcome.error),
        "mean_score": sum(o.score for o in scored) / max(len(scored), 1),
        "faithfulness": faithful,
        **{f"rate_{key}": value for key, value in per_criterion.items()},
    }


@dataclass(frozen=True)
class StuckOutcome:
    id: str
    stuck: bool
    final_route: str
    recommended_at: int | None  # turno (1-based) en que se disparó la recomendación, si ocurrió
    error: str | None = None


def stuck_summary(outcomes: list[StuckOutcome]) -> dict:
    stuck = [o for o in outcomes if not o.error and o.stuck]
    calm = [o for o in outcomes if not o.error and not o.stuck]
    recalled = sum(1 for o in stuck if o.recommended_at is not None)
    false_positive = sum(1 for o in calm if o.recommended_at is not None)
    return {
        "cases": len(outcomes),
        "errors": sum(1 for outcome in outcomes if outcome.error),
        "stuck_recall": recalled / len(stuck) if stuck else 0.0,
        "false_recommend_rate": false_positive / len(calm) if calm else 0.0,
        "mean_recall_turn": (
            sum(o.recommended_at for o in stuck if o.recommended_at is not None) / max(recalled, 1)
            if recalled
            else None
        ),
    }

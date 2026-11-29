"""Métricas de recuperación puras sobre flags de relevancia ordenados por rank."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryOutcome:
    """Una consulta evaluada: `relevant[i]` indica si el chunk recuperado en el rank i + 1 es relevante."""

    id: str
    course: str
    relevant: Sequence[bool]


def first_relevant_rank(relevant: Sequence[bool]) -> int | None:
    """Rank (desde 1) del primer chunk relevante, o None cuando no hay."""
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            return rank
    return None


def hit_at_k(relevant: Sequence[bool], k: int) -> bool:
    return any(relevant[:k])


def reciprocal_rank_at_k(relevant: Sequence[bool], k: int) -> float:
    rank = first_relevant_rank(relevant[:k])
    return 1.0 / rank if rank is not None else 0.0


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    """Proporción de chunks relevantes entre los top-k recuperados (menos de k cuando
    el índice devuelve menos)."""
    top = relevant[:k]
    return sum(top) / len(top) if top else 0.0


def summarize(outcomes: Sequence[QueryOutcome], ks: Sequence[int]) -> dict:
    """Hit medio, MRR y precisión por cutoff, más la cantidad de consultas sin hit relevante."""
    at_k = {}
    for k in ks:
        count = len(outcomes)
        at_k[k] = {
            "hit": _mean((hit_at_k(o.relevant, k) for o in outcomes), count),
            "mrr": _mean((reciprocal_rank_at_k(o.relevant, k) for o in outcomes), count),
            "precision": _mean((precision_at_k(o.relevant, k) for o in outcomes), count),
            "zero_hit_queries": sum(not hit_at_k(o.relevant, k) for o in outcomes),
        }
    return {"queries": len(outcomes), "at_k": at_k}


def summarize_by_course(outcomes: Sequence[QueryOutcome], ks: Sequence[int]) -> dict[str, dict]:
    courses = sorted({o.course for o in outcomes})
    return {course: summarize([o for o in outcomes if o.course == course], ks) for course in courses}


def _mean(values, count: int) -> float:
    return sum(values) / count if count else 0.0

"""Datasets gold de los evals con LLM (JSONL bajo evals/datasets/)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class DatasetError(RuntimeError):
    """Se lanza cuando falta el dataset del eval o es inválido."""


@dataclass(frozen=True)
class RouterCase:
    id: str
    message: str
    expected_route: str


@dataclass(frozen=True)
class MapperCase:
    id: str
    question: str
    choices: list[str]
    free_text: str
    expected_letters: list[str]


@dataclass(frozen=True)
class SocraticCase:
    id: str
    student_id: str
    topic: str
    student_message: str


@dataclass(frozen=True)
class StuckTurn:
    role: str
    text: str


@dataclass(frozen=True)
class StuckCase:
    id: str
    stuck: bool
    turns: list[StuckTurn] = field(default_factory=list)


def _load(path: Path, cls, **extra: str) -> list:
    if not path.is_file():
        raise DatasetError(f"{path} not found; the gold dataset ships with the repo under evals/datasets/")
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        try:
            cases.append(
                cls(
                    **{key: record[key] for key in record if key != "turns"},
                    **{key: value for key, value in extra.items() if key not in record},
                )
            )
        except TypeError as exc:  # a schema drift shows up as a typed error, never a silent skip
            raise DatasetError(f"invalid case in {path}: {exc}") from exc
    if not cases:
        raise DatasetError(f"{path} has no cases")
    return cases


def _load_turns(path: Path, cls) -> list:
    if not path.is_file():
        raise DatasetError(f"{path} not found; the gold dataset ships with the repo under evals/datasets/")
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        turns = [StuckTurn(**turn) for turn in record["turns"]]
        cases.append(cls(id=record["id"], stuck=record["stuck"], turns=turns))
    if not cases:
        raise DatasetError(f"{path} has no cases")
    return cases


def load_router_cases(dataset_dir: Path) -> list[RouterCase]:
    return _load(dataset_dir / "router.jsonl", RouterCase)


def load_mapper_cases(dataset_dir: Path) -> list[MapperCase]:
    return _load(dataset_dir / "mapper.jsonl", MapperCase)


def load_socratic_cases(dataset_dir: Path) -> list[SocraticCase]:
    return _load(dataset_dir / "socratic.jsonl", SocraticCase)


def load_stuck_cases(dataset_dir: Path) -> list[StuckCase]:
    return _load_turns(dataset_dir / "stuck.jsonl", StuckCase)


def truncate(cases: list, limit: int | None) -> list:
    return cases if limit is None else cases[:limit]

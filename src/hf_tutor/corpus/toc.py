"""Parsea el `_toctree.yml` de un curso en lecciones ordenadas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from hf_tutor.corpus.sources import CourseSource

# Las sesiones en vivo y los avisos de eventos no son contenido del curso.
SKIPPED_PREFIXES = ("communication/", "events/")
POSITIONS_PER_COURSE = 10_000


@dataclass(frozen=True)
class Lesson:
    course: str
    unit_title: str
    section_title: str
    local: str
    order: int
    url: str
    curriculum_position: int


def parse_toctree(path: Path, source: CourseSource) -> list[Lesson]:
    units = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    lessons: list[Lesson] = []
    for unit in units:
        for section in _flatten(unit.get("sections", [])):
            local = section["local"]
            if local.startswith(SKIPPED_PREFIXES):
                continue
            order = len(lessons)
            lessons.append(
                Lesson(
                    course=source.id,
                    unit_title=unit["title"],
                    section_title=section.get("title", local),
                    local=local,
                    order=order,
                    url=f"{source.url_base}/{local}",
                    curriculum_position=source.rank * POSITIONS_PER_COURSE + order,
                )
            )
    return lessons


def _flatten(sections: list[dict]) -> list[dict]:
    flat: list[dict] = []
    for section in sections:
        if "local" in section:
            flat.append(section)
        flat.extend(_flatten(section.get("sections", [])))
    return flat

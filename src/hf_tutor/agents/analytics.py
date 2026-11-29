"""Analítica orientada al docente: un evento SQLite por turno de chat, más queries para el panel docente."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    student_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    route TEXT NOT NULL,
    topic TEXT,
    confusion INTEGER NOT NULL DEFAULT 0,
    misconception TEXT,
    sentiment TEXT,
    exam_quiz_id TEXT,
    exam_correct INTEGER,
    recommended TEXT NOT NULL DEFAULT '[]'
)
"""
_TOPIC = "lower(trim(topic))"
_HAS_TOPIC = "topic IS NOT NULL AND trim(topic) != ''"


def _now() -> str:
    return datetime.now(UTC).isoformat()


class AnalyticsStore:
    def __init__(self, path: Path, clock: Callable[[], str] = _now) -> None:
        self.path = path
        self._clock = clock
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _rows(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with closing(self._connect()) as conn:
            return conn.execute(sql, params).fetchall()

    def record(
        self,
        *,
        student_id: str,
        thread_id: str,
        route: str,
        topic: str | None = None,
        confusion: bool = False,
        misconception: str | None = None,
        sentiment: str | None = None,
        exam_quiz_id: str | None = None,
        exam_correct: bool | None = None,
        recommended: list[dict[str, Any]] | None = None,
    ) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO events (ts, student_id, thread_id, route, topic, confusion, misconception, "
                "sentiment, exam_quiz_id, exam_correct, recommended) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    self._clock(),
                    student_id,
                    thread_id,
                    route,
                    topic,
                    int(confusion),
                    misconception,
                    sentiment,
                    exam_quiz_id,
                    None if exam_correct is None else int(exam_correct),
                    json.dumps(recommended or []),
                ),
            )

    def events(self, student_id: str | None = None) -> list[dict[str, Any]]:
        where, params = ("WHERE student_id = ?", (student_id,)) if student_id is not None else ("", ())
        rows = self._rows(f"SELECT * FROM events {where} ORDER BY id", params)
        return [_event(row) for row in rows]

    def events_per_student(self) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT student_id, count(*) AS events, max(ts) AS last_seen FROM events "
            "GROUP BY student_id ORDER BY events DESC, student_id"
        )
        return [dict(row) for row in rows]

    def confusion_by_topic(self, limit: int = 10, student_id: str | None = None) -> list[dict[str, Any]]:
        clause, params = _student_clause(student_id)
        rows = self._rows(
            f"SELECT {_TOPIC} AS topic, count(*) AS confusions FROM events "
            f"WHERE confusion = 1 AND {_HAS_TOPIC}{clause} GROUP BY {_TOPIC} "
            "ORDER BY confusions DESC, topic LIMIT ?",
            (*params, limit),
        )
        return [dict(row) for row in rows]

    def exam_accuracy_by_topic(self, student_id: str | None = None) -> list[dict[str, Any]]:
        clause, params = _student_clause(student_id)
        rows = self._rows(
            f"SELECT {_TOPIC} AS topic, count(*) AS attempts, sum(exam_correct) AS correct FROM events "
            f"WHERE exam_correct IS NOT NULL AND {_HAS_TOPIC}{clause} GROUP BY {_TOPIC} ORDER BY topic",
            params,
        )
        return [
            {
                "topic": row["topic"],
                "attempts": row["attempts"],
                "correct": row["correct"],
                "accuracy": row["correct"] / row["attempts"],
            }
            for row in rows
        ]

    def recent_misconceptions(self, student_id: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        clause, params = _student_clause(student_id)
        rows = self._rows(
            "SELECT ts, student_id, topic, misconception FROM events "
            f"WHERE misconception IS NOT NULL AND trim(misconception) != ''{clause} "
            "ORDER BY id DESC LIMIT ?",
            (*params, limit),
        )
        return [dict(row) for row in rows]

    def recommendations(self, student_id: str | None = None) -> list[dict[str, Any]]:
        return [
            {
                "ts": event["ts"],
                "student_id": event["student_id"],
                "topic": event["topic"],
                "title": lesson["title"],
                "url": lesson["url"],
            }
            for event in self.events(student_id)
            for lesson in event["recommended"]
        ]

    def report_markdown(self) -> str:
        """Reporte markdown del docente (español) sobre las cuatro queries existentes."""
        lines = ["# Reporte del docente", "", f"Generado: {self._clock()}", ""]
        lines += ["## Actividad por estudiante", ""]
        per_student = self.events_per_student()
        if not per_student:
            lines.append("Todavía no hay actividad de estudiantes.")
            return "\n".join(lines) + "\n"
        lines += ["| Estudiante | Eventos | Última actividad |", "|---|---|---|"]
        lines += [
            f"| {row['student_id']} | {row['events']} | {row['last_seen']} |" for row in per_student
        ]

        confusion = self.confusion_by_topic()
        lines += ["", "## Confusión por tema", "", "| Tema | Confusiones |", "|---|---|"]
        lines += [f"| {row['topic']} | {row['confusions']} |" for row in confusion] or [
            "Todavía no hay temas con confusión."
        ]

        exams = self.exam_accuracy_by_topic()
        lines += [
            "",
            "## Precisión en exámenes por tema",
            "",
            "| Tema | Intentos | Aciertos | Precisión |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {row['topic']} | {row['attempts']} | {row['correct']} | {row['accuracy']:.0%} |"
            for row in exams
        ] or ["Todavía no hay exámenes calificados."]

        recommendations = self.recommendations()
        lines += ["", "## Recomendaciones entregadas", ""]
        lines += [
            f"- {row['student_id']} — [{row['title']}]({row['url']}) ({row['topic'] or 'sin tema'})"
            for row in recommendations
        ] or ["Todavía no hay recomendaciones."]

        misconceptions = self.recent_misconceptions()
        lines += ["", "## Errores conceptuales recientes", ""]
        lines += [
            f"- {row['student_id']} ({row['topic'] or 'sin tema'}): {row['misconception']}"
            for row in misconceptions
        ] or ["Todavía no hay errores conceptuales registrados."]
        return "\n".join(lines) + "\n"


def _event(row: sqlite3.Row) -> dict[str, Any]:
    event = dict(row)
    event["confusion"] = bool(event["confusion"])
    if event["exam_correct"] is not None:
        event["exam_correct"] = bool(event["exam_correct"])
    event["recommended"] = json.loads(event["recommended"])
    return event


def _student_clause(student_id: str | None) -> tuple[str, tuple]:
    return (" AND student_id = ?", (student_id,)) if student_id is not None else ("", ())

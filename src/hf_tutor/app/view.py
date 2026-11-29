"""Helpers puros que convierten la salida del grafo en lo que muestran las páginas."""

from __future__ import annotations

import re
from typing import Any

from hf_tutor.agents.rules import letter

LESSON_BASE = "https://huggingface.co/learn/"
_LESSON_URL = re.compile(re.escape(LESSON_BASE) + r"[^\s)\]>\"']+")
_TRAILING = ".,;:!?"


def lesson_links(text: str) -> list[tuple[str, str]]:
    """(label, url) por cada URL distinta de lección citada en `text`, en orden de aparición."""
    links: dict[str, str] = {}
    for match in _LESSON_URL.finditer(text):
        url = match.group().rstrip(_TRAILING)
        links.setdefault(url, url.removeprefix(LESSON_BASE))
    return [(label, url) for url, label in links.items()]


def exam_choices(exam: dict[str, Any] | None) -> str | None:
    """La pregunta de examen activa con opciones con letras en markdown; None cuando nada espera respuesta."""
    if not exam or not exam.get("awaiting_answer"):
        return None
    choices = [f"**{letter(i)})** {choice['text']}" for i, choice in enumerate(exam["choices"])]
    return "\n\n".join([f"**{exam['question']}**", *choices])

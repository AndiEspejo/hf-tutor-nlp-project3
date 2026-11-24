"""Pure helpers that turn graph output into what the pages display."""

from __future__ import annotations

import re
from typing import Any

from hf_tutor.agents.rules import letter

LESSON_BASE = "https://huggingface.co/learn/"
_LESSON_URL = re.compile(re.escape(LESSON_BASE) + r"[^\s)\]>\"']+")
_TRAILING = ".,;:!?"


def lesson_links(text: str) -> list[tuple[str, str]]:
    """(label, url) for each distinct course lesson URL cited in `text`, in order of appearance."""
    links: dict[str, str] = {}
    for match in _LESSON_URL.finditer(text):
        url = match.group().rstrip(_TRAILING)
        links.setdefault(url, url.removeprefix(LESSON_BASE))
    return [(label, url) for url, label in links.items()]


def exam_choices(exam: dict[str, Any] | None) -> str | None:
    """The open exam question with lettered choices as markdown; None when nothing awaits an answer."""
    if not exam or not exam.get("awaiting_answer"):
        return None
    choices = [f"**{letter(i)})** {choice['text']}" for i, choice in enumerate(exam["choices"])]
    return "\n\n".join([f"**{exam['question']}**", *choices])

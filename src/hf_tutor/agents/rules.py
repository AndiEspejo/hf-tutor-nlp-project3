"""Deterministic tutoring rules: routing overrides, answer parsing, grading."""

from __future__ import annotations

import re
import string

from hf_tutor.agents.i18n import DEFAULT_LANGUAGE, text

STRUGGLE_THRESHOLD = 2

_SEPARATORS = {"and", "y", "&", "+", ","}
_FILLER = {
    "option",
    "options",
    "opcion",
    "opciones",
    "opción",
    "answer",
    "answers",
    "respuesta",
    "the",
    "is",
    "es",
    "la",
    "el",
}


def parse_letters(text: str, n_choices: int) -> list[int] | None:
    """Zero-based choice indices when `text` is only letters ("b", "A y C"); None for free text."""
    tokens = re.findall(r"[^\W\d_]+|[&+,]", text.lower())
    selected: set[int] = set()
    for token in tokens:
        if token in _SEPARATORS or token in _FILLER:
            continue
        if len(token) == 1 and token in string.ascii_lowercase:
            index = ord(token) - ord("a")
            if index >= n_choices:
                return None
            selected.add(index)
        else:
            return None
    return sorted(selected) or None


def decide_route(route: str, confusion: bool, struggle: int, *, exam_awaiting: bool) -> tuple[str, int]:
    """Apply the deterministic overrides to the router's route; returns (node, new struggle)."""
    if exam_awaiting:
        return "exam_grade", struggle
    if route == "tutor":
        if not confusion:
            return "tutor", 0
        struggle += 1
        return ("recommend" if struggle >= STRUGGLE_THRESHOLD else "tutor"), struggle
    if route == "exam":
        return "exam_ask", struggle
    return route, struggle


def format_question(exam: dict, language: str = DEFAULT_LANGUAGE) -> str:
    lines = [f"{text(language, 'question_header')}: {exam['question']}", ""]
    lines += [f"{letter(i)}) {choice['text']}" for i, choice in enumerate(exam["choices"])]
    reply = text(language, "reply_many" if len(exam["correct"]) > 1 else "reply_one")
    return "\n".join([*lines, "", reply])


def grade_answer(exam: dict, selected: list[int], language: str = DEFAULT_LANGUAGE) -> tuple[bool, str]:
    """Grade `selected` against the gold answer; feedback comes from the gold `explain` fields.

    The explanations are course content and stay in English; `explain_label` marks them when the
    surrounding feedback is in another language.
    """
    correct = exam["correct"]
    is_correct = sorted(selected) == sorted(correct)
    label = text(language, "explain_label")
    chosen = [_explain_line(exam, i) for i in sorted(selected)]
    if is_correct:
        return True, "\n".join([text(language, "correct"), "", *([label] if label else []), *chosen])
    missing = [_explain_line(exam, i) for i in correct if i not in selected]
    answer = ", ".join(letter(i) for i in correct)
    return False, "\n".join(
        [
            text(language, "incorrect"),
            "",
            *([label] if label else []),
            *chosen,
            "",
            f"{text(language, 'correct_answer')}: {answer}",
            *missing,
        ]
    )


def letter(index: int) -> str:
    return string.ascii_uppercase[index]


def _explain_line(exam: dict, index: int) -> str:
    return f"{letter(index)}) {exam['choices'][index]['explain']}"

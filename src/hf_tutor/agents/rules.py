"""Reglas de tutoría deterministas: overrides de enrutado, parsing de respuestas, corrección."""

from __future__ import annotations

import re
import string

from hf_tutor.agents.i18n import text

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
    """Índices base-cero de las opciones cuando `text` es solo letras ("b", "A y C");
    None para texto libre."""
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
    """Aplica las overrides deterministas a la ruta del router; devuelve (nodo, nuevo struggle)."""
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


def format_question(exam: dict) -> str:
    lines = [f"{text('question_header')}: {exam['question']}", ""]
    lines += [f"{letter(i)}) {choice['text']}" for i, choice in enumerate(exam["choices"])]
    reply = text("reply_many" if len(exam["correct"]) > 1 else "reply_one")
    return "\n".join([*lines, "", reply])


def grade_answer(exam: dict, selected: list[int]) -> tuple[bool, str]:
    """Califica `selected` contra la respuesta gold; el feedback sale de los campos `explain` gold.

    Las explicaciones son contenido del curso y quedan en inglés; `explain_label` lo marca así.
    """
    correct = exam["correct"]
    is_correct = sorted(selected) == sorted(correct)
    chosen = [_explain_line(exam, i) for i in sorted(selected)]
    if is_correct:
        return True, "\n".join([text("correct"), "", text("explain_label"), *chosen])
    missing = [_explain_line(exam, i) for i in correct if i not in selected]
    answer = ", ".join(letter(i) for i in correct)
    return False, "\n".join(
        [
            text("incorrect"),
            "",
            text("explain_label"),
            *chosen,
            "",
            f"{text('correct_answer')}: {answer}",
            *missing,
        ]
    )


def letter(index: int) -> str:
    return string.ascii_uppercase[index]


def _explain_line(exam: dict, index: int) -> str:
    return f"{letter(index)}) {exam['choices'][index]['explain']}"

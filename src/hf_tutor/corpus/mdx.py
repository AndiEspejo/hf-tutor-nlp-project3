"""Convierte las páginas MDX de los cursos en markdown plano y extrae sus preguntas de quiz."""

from __future__ import annotations

import re
from dataclasses import dataclass

FENCE = re.compile(r"(^```.*?^```[ \t]*$)", re.MULTILINE | re.DOTALL)
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
ANCHOR = re.compile(r"\[\[[^\]]+\]\]")
QUESTION_BLOCK = re.compile(r"<Question\b.*?\]\}\s*/>", re.DOTALL)
SELF_CLOSING_COMPONENT = re.compile(r"<[A-Z][A-Za-z]*\b[^<>]*?/>", re.DOTALL)
HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>", re.DOTALL)
ADMONITION = re.compile(r"^>\s*\[![A-Z]+\]\s*\n", re.MULTILINE)
BLANK_RUNS = re.compile(r"\n{3,}")

HEADING = re.compile(r"^#{2,4}\s+(.+?)\s*$", re.MULTILINE)
QUESTION_NUMBER = re.compile(r"^(?:Q?\d+[.:)]\s*)")
FIELD = re.compile(r"\b(text|explain|correct)\s*:\s*(\"(?:[^\"\\]|\\.)*\"|true|false)")


def clean_mdx(text: str) -> str:
    """Elimina componentes MDX, HTML y markup de doc-builder conservando la prosa y los bloques de código."""
    parts = FENCE.split(text)
    cleaned = [part if FENCE.fullmatch(part) else _clean_prose(part) for part in parts]
    return BLANK_RUNS.sub("\n\n", "".join(cleaned)).strip()


def _clean_prose(text: str) -> str:
    text = COMMENT.sub("", text)
    text = QUESTION_BLOCK.sub("", text)
    text = SELF_CLOSING_COMPONENT.sub("", text)
    text = HTML_TAG.sub("", text)
    text = ADMONITION.sub("", text)
    text = ANCHOR.sub("", text)
    return re.sub(r"[ \t]+\n", "\n", text)


@dataclass(frozen=True)
class QuizChoice:
    text: str
    explain: str
    correct: bool


@dataclass(frozen=True)
class QuizQuestion:
    question: str
    choices: tuple[QuizChoice, ...]

    @property
    def correct_indices(self) -> list[int]:
        return [i for i, choice in enumerate(self.choices) if choice.correct]


def parse_quiz(text: str) -> list[QuizQuestion]:
    """Extrae cada bloque `<Question>` con el encabezado y el contexto que lo preceden."""
    questions: list[QuizQuestion] = []
    cursor = 0
    for block in QUESTION_BLOCK.finditer(text):
        before = text[cursor : block.start()]
        headings = list(HEADING.finditer(before))
        if headings:
            last = headings[-1]
            title = QUESTION_NUMBER.sub("", ANCHOR.sub("", last.group(1))).strip()
            context = clean_mdx(before[last.end() :])
            stem = f"{title}\n{context}" if context else title
        else:
            stem = clean_mdx(before)
        questions.append(QuizQuestion(question=stem, choices=_parse_choices(block.group(0))))
        cursor = block.end()
    return questions


def _parse_choices(block: str) -> tuple[QuizChoice, ...]:
    choices: list[dict[str, str | bool]] = []
    for name, raw in FIELD.findall(block):
        if name == "text":
            choices.append({"text": _unquote(raw), "explain": "", "correct": False})
        elif choices and name == "explain":
            choices[-1]["explain"] = _unquote(raw)
        elif choices and name == "correct":
            choices[-1]["correct"] = raw == "true"
    return tuple(QuizChoice(str(c["text"]), str(c["explain"]), bool(c["correct"])) for c in choices)


def _unquote(raw: str) -> str:
    value = raw[1:-1]
    value = re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), value)
    return HTML_TAG.sub("", value).strip()

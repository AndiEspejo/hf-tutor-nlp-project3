"""Interfaces acotadas entre el grafo y los LLM, para que la lógica del grafo corra offline con fakes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


class RouterDecision(BaseModel):
    """Lo que el LLM supervisor decide sobre el último mensaje del estudiante."""

    route: Literal["tutor", "exam", "recommend", "off_topic"] = Field(
        description="tutor: learn or ask about course content; exam: wants a quiz or exam question; "
        "recommend: asks what to review or study before; off_topic: unrelated to the courses"
    )
    topic: str = Field(default="", description="Short course topic of the message in English, or empty")
    confusion: bool = Field(default=False, description="True if the student is confused or stuck")


class AnalystRecord(BaseModel):
    """Extracción por turno para el docente."""

    topic: str = Field(default="", description="Course topic discussed in this turn, in English")
    confusion: bool = Field(default=False, description="True if the student showed confusion")
    misconception: str | None = Field(default=None, description="A concrete misconception, if any")
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"


@dataclass(frozen=True)
class TutorContext:
    """Contexto de runtime entregado al agente tutor; sus tools lo leen."""

    topic_position: int | None = None


class Router(Protocol):
    def route(self, messages: list[BaseMessage], topic: str | None) -> RouterDecision: ...


class TutorAgent(Protocol):
    """El runnable de `create_agent`: `invoke({"messages": [...]}, context=TutorContext(...))`."""

    def invoke(self, payload: dict[str, Any], *, context: TutorContext | None = None) -> dict[str, Any]: ...


class AnswerMapper(Protocol):
    def map(self, question: str, choices: list[str], text: str) -> list[int]:
        """Índices base-cero de las opciones a las que refiere una respuesta en texto libre
    (vacío si no es claro)."""


class MessageWriter(Protocol):
    def recommendation_intro(self, messages: list[BaseMessage], topic: str) -> str: ...

    def redirect(self, messages: list[BaseMessage]) -> str: ...


class AnalystExtractor(Protocol):
    def extract(self, messages: list[BaseMessage]) -> AnalystRecord: ...


class QuestionTranslator(Protocol):
    """Traduce la pregunta y sus opciones al español; se llama una vez por pregunta presentada."""

    def translate(self, question: str, choices: list[str]) -> tuple[str, list[str]]: ...


class TeacherReporter(Protocol):
    """Reporte autónomo del docente: decide si el turno vale y publica el reporte en Drive."""

    def should_update(
        self,
        messages: list[BaseMessage],
        exam_result: dict[str, Any] | None,
        recommended: list[dict[str, Any]],
    ) -> bool: ...

    def publish(self, markdown: str) -> str: ...


@dataclass(frozen=True)
class Deps:
    router: Router
    tutor: TutorAgent
    mapper: AnswerMapper
    writer: MessageWriter
    analyst: AnalystExtractor
    translator: QuestionTranslator | None = None
    reporter: TeacherReporter | None = None

"""Narrow interfaces between the graph and the LLMs, so the graph logic runs offline with fakes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


class RouterDecision(BaseModel):
    """What the supervisor LLM decides about the latest student message."""

    route: Literal["tutor", "exam", "recommend", "off_topic"] = Field(
        description="tutor: learn or ask about course content; exam: wants a quiz or exam question; "
        "recommend: asks what to review or study before; off_topic: unrelated to the courses"
    )
    topic: str = Field(default="", description="Short course topic of the message in English, or empty")
    confusion: bool = Field(default=False, description="True if the student is confused or stuck")


class AnalystRecord(BaseModel):
    """Per-turn extraction for the teacher."""

    topic: str = Field(default="", description="Course topic discussed in this turn, in English")
    confusion: bool = Field(default=False, description="True if the student showed confusion")
    misconception: str | None = Field(default=None, description="A concrete misconception, if any")
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"


@dataclass(frozen=True)
class TutorContext:
    """Runtime context handed to the tutor agent; its tools read it."""

    topic_position: int | None = None


class Router(Protocol):
    def route(self, messages: list[BaseMessage], topic: str | None) -> RouterDecision: ...


class TutorAgent(Protocol):
    """The `create_agent` runnable: `invoke({"messages": [...]}, context=TutorContext(...))`."""

    def invoke(self, payload: dict[str, Any], *, context: TutorContext | None = None) -> dict[str, Any]: ...


class AnswerMapper(Protocol):
    def map(self, question: str, choices: list[str], text: str) -> list[int]:
        """Zero-based indices of the choices a free-text answer refers to (empty when unclear)."""


class MessageWriter(Protocol):
    def recommendation_intro(self, messages: list[BaseMessage], topic: str) -> str: ...

    def redirect(self, messages: list[BaseMessage]) -> str: ...


class AnalystExtractor(Protocol):
    def extract(self, messages: list[BaseMessage]) -> AnalystRecord: ...


@dataclass(frozen=True)
class Deps:
    router: Router
    tutor: TutorAgent
    mapper: AnswerMapper
    writer: MessageWriter
    analyst: AnalystExtractor

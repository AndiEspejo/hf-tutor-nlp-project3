"""Implementaciones de las interfaces LLM respaldadas por un proveedor de LLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from hf_tutor.agents.drive_report import McpDrivePublisher
from hf_tutor.agents.graph import message_text
from hf_tutor.agents.interfaces import AnalystRecord, Deps, RouterDecision, TutorContext
from hf_tutor.agents.rules import letter
from hf_tutor.agents.tools import make_course_tools
from hf_tutor.config import Settings
from hf_tutor.corpus.index import CourseIndex

RECENT_MESSAGES = 6

ROUTER_PROMPT = """You route messages in a tutoring chat about the Hugging Face NLP/LLM and Agents courses.
Pick one route for the student's latest message:
- tutor: the student wants to learn, asks about course content, or answers a tutor question.
- exam: the student asks for a quiz, test, or exam question.
- recommend: the student asks what to review or which earlier lessons to study.
- off_topic: unrelated to the courses.
Also give the course topic of the message as a short English phrase (empty if none) and whether the
student seems confused or stuck. Current topic of the conversation: {topic}."""

TUTOR_PROMPT = """You are a Socratic tutor for the Hugging Face NLP/LLM and Agents courses.
- Ground everything in the course: call search_course before explaining a concept, and
  search_earlier_lessons when the student seems to lack a prerequisite.
- Guide with questions and hints; never hand over the final answer outright. Ask one question at a time.
- Cite the lesson URLs of the material you used.
- Always answer in Spanish (the interaction is Spanish only), while keeping course content, lesson
  titles, and URLs in their original English."""

INTRO_PROMPT = """You are a friendly tutor. The student seems stuck on "{topic}". Write one or two short,
encouraging sentences in Spanish saying you will point them to earlier lessons worth reviewing. Do not
list lessons or URLs; they are appended after your text."""

REDIRECT_PROMPT = """You are a friendly tutor for the Hugging Face NLP/LLM and Agents courses. The student's
message is unrelated to them. In one or two sentences in Spanish, politely say you can only help with
those course topics and invite them to ask about one."""

MAPPER_PROMPT = """A student answered a multiple-choice question in free text. Say which options their answer
selects. Do not judge correctness; only map the answer to option letters (empty if unclear).

Question: {question}
Options:
{options}

Student answer: {text}"""

ANALYST_PROMPT = """You analyse a tutoring chat to give the teacher useful insights. From the latest exchange
extract: the course topic (short English phrase), whether the student showed confusion, a concrete
misconception if there is one (otherwise null), and the student's sentiment."""

TRANSLATE_PROMPT = """Translate this quiz question and its answer choices to Spanish, for a student who
studies in Spanish. Keep technical terms, code snippets, and proper names as they are. Do not answer the
question; translate it faithfully, keeping the same order.

Question: {question}

Choices:
{choices}"""

REPORTER_PROMPT = """You maintain a teacher's Drive report for a tutoring chat. Decide whether the latest
exchange is worth adding to the report. Say yes when the student took or graded an exam, showed confusion
or a misconception, or received a lesson recommendation. Say no for routine tutoring or small talk.

Exam graded this turn: {exam}
Lessons recommended this turn: {recommended}"""


class SelectedLetters(BaseModel):
    letters: list[str] = Field(
        default_factory=list, description="Option letters the answer selects, e.g. ['B']"
    )


class QuestionTranslation(BaseModel):
    question: str = Field(description="The question translated to Spanish")
    choices: list[str] = Field(description="Every answer choice translated to Spanish, same order")


class ReportDecision(BaseModel):
    update: bool = Field(description="True when this exchange is worth adding to the teacher report")


def structured_method(settings: Settings) -> str:
    """Estrategia de salida estructurada para el proveedor.

    Claude Sonnet 5.5 rechaza el tool calling forzado, así que necesita `json_schema`; los modelos
    abiertos de OpenRouter son más confiables con `function_calling`, en torno a la cual se diseñó
    el grafo.
    """
    return "json_schema" if settings.provider == "anthropic" else "function_calling"


def make_llm(settings: Settings, temperature: float = 0.0) -> ChatOpenAI | ChatAnthropic:
    """Construye el modelo de chat para el proveedor configurado (`openrouter` por defecto).

    `temperature` se ignora en Anthropic: Claude Sonnet 5.5 rechaza cualquier valor distinto de su
    default, así que pasarla haría fallar cada llamada.
    """
    if settings.provider == "anthropic":
        return ChatAnthropic(
            model=settings.chat_model,
            api_key=settings.anthropic_api_key,
            max_tokens=2048,
        )
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        temperature=temperature,
    )


class LLMRouter:
    def __init__(self, llm: Any, method: str = "function_calling") -> None:
        self._chain = llm.with_structured_output(RouterDecision, method=method)

    def route(self, messages: list[BaseMessage], topic: str | None) -> RouterDecision:
        system = SystemMessage(content=ROUTER_PROMPT.format(topic=topic or "none"))
        return self._chain.invoke([system, *messages[-RECENT_MESSAGES:]])


class LLMAnswerMapper:
    def __init__(self, llm: Any, method: str = "function_calling") -> None:
        self._chain = llm.with_structured_output(SelectedLetters, method=method)

    def map(self, question: str, choices: list[str], text: str) -> list[int]:
        options = "\n".join(f"{letter(i)}) {choice}" for i, choice in enumerate(choices))
        prompt = MAPPER_PROMPT.format(question=question, options=options, text=text)
        result = self._chain.invoke([HumanMessage(content=prompt)])
        indices = {ord(item.strip().upper()[:1]) - ord("A") for item in result.letters if item.strip()}
        return sorted(i for i in indices if 0 <= i < len(choices))


class LLMMessageWriter:
    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def recommendation_intro(self, messages: list[BaseMessage], topic: str) -> str:
        return self._write(INTRO_PROMPT.format(topic=topic), messages)

    def redirect(self, messages: list[BaseMessage]) -> str:
        return self._write(REDIRECT_PROMPT, messages)

    def _write(self, prompt: str, messages: list[BaseMessage]) -> str:
        reply = self._llm.invoke([SystemMessage(content=prompt), *messages[-RECENT_MESSAGES:]])
        return message_text(reply.content)


class LLMTranslator:
    def __init__(self, llm: Any, method: str = "function_calling") -> None:
        self._chain = llm.with_structured_output(QuestionTranslation, method=method)

    def translate(self, question: str, choices: list[str]) -> tuple[str, list[str]]:
        options = "\n".join(f"{letter(i)}) {choice}" for i, choice in enumerate(choices))
        prompt = TRANSLATE_PROMPT.format(question=question, choices=options)
        result: QuestionTranslation = self._chain.invoke([HumanMessage(content=prompt)])
        if len(result.choices) != len(choices):
            raise ValueError(
                f"translator returned {len(result.choices)} choices for {len(choices)} options"
            )
        return result.question.strip(), [choice.strip() for choice in result.choices]


class LLMReporter:
    """Decide con el LLM si el turno merece reporte; publicar lo hace un publisher (MCP de Drive)."""

    def __init__(self, llm: Any, publisher: Any, method: str = "function_calling") -> None:
        self._chain = llm.with_structured_output(ReportDecision, method=method)
        self._publisher = publisher

    def should_update(
        self,
        messages: list[BaseMessage],
        exam_result: dict[str, Any] | None,
        recommended: list[dict[str, Any]],
    ) -> bool:
        transcript = "\n".join(f"{getattr(m, 'type', '?')}: {m.content}" for m in messages[-RECENT_MESSAGES:])
        prompt = REPORTER_PROMPT.format(
            exam=json.dumps(exam_result) if exam_result else "no",
            recommended="; ".join(lesson.get("title", "") for lesson in recommended) or "no",
        )
        decision: ReportDecision = self._chain.invoke(
            [SystemMessage(content=prompt), HumanMessage(content=transcript)]
        )
        return bool(decision.update)

    def publish(self, markdown: str) -> str:
        return self._publisher.publish(markdown)


class LLMAnalystExtractor:
    def __init__(self, llm: Any, method: str = "function_calling") -> None:
        self._chain = llm.with_structured_output(AnalystRecord, method=method)

    def extract(self, messages: list[BaseMessage]) -> AnalystRecord:
        speakers = {"human": "Student", "ai": "Tutor"}
        transcript = "\n".join(f"{speakers.get(m.type, m.type)}: {m.content}" for m in messages)
        return self._chain.invoke([SystemMessage(content=ANALYST_PROMPT), HumanMessage(content=transcript)])


def build_deps(settings: Settings, index: CourseIndex) -> Deps:
    method = structured_method(settings)
    tutor = create_agent(
        make_llm(settings, temperature=0.3),
        make_course_tools(index),
        system_prompt=TUTOR_PROMPT,
        context_schema=TutorContext,
    )
    return Deps(
        router=LLMRouter(make_llm(settings), method=method),
        tutor=tutor,
        mapper=LLMAnswerMapper(make_llm(settings), method=method),
        writer=LLMMessageWriter(make_llm(settings, temperature=0.5)),
        analyst=LLMAnalystExtractor(make_llm(settings), method=method),
        translator=LLMTranslator(make_llm(settings), method=method),
        reporter=None
        if not settings.drive_report
        else LLMReporter(
            make_llm(settings),
            McpDrivePublisher(
                settings.drive_mcp_url,
                settings.drive_access_token,
                settings.drive_project,
                id_path=Path(settings.data_dir) / "drive_report_id.txt",
            ),
            method=method,
        ),
    )

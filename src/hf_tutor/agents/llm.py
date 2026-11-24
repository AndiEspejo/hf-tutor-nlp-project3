"""OpenRouter-backed implementations of the LLM interfaces."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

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
- Reply in the language the student writes in."""

INTRO_PROMPT = """You are a friendly tutor. The student seems stuck on "{topic}". Write one or two short,
encouraging sentences, in the student's language, saying you will point them to earlier lessons worth
reviewing. Do not list lessons or URLs; they are appended after your text."""

REDIRECT_PROMPT = """You are a friendly tutor for the Hugging Face NLP/LLM and Agents courses. The student's
message is unrelated to them. In one or two sentences, in the student's language, politely say you can only
help with those course topics and invite them to ask about one."""

MAPPER_PROMPT = """A student answered a multiple-choice question in free text. Say which options their answer
selects. Do not judge correctness; only map the answer to option letters (empty if unclear).

Question: {question}
Options:
{options}

Student answer: {text}"""

ANALYST_PROMPT = """You analyse a tutoring chat to give the teacher useful insights. From the latest exchange
extract: the course topic (short English phrase), whether the student showed confusion, a concrete
misconception if there is one (otherwise null), and the student's sentiment."""


class SelectedLetters(BaseModel):
    letters: list[str] = Field(
        default_factory=list, description="Option letters the answer selects, e.g. ['B']"
    )


def make_llm(settings: Settings, temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        temperature=temperature,
    )


class LLMRouter:
    def __init__(self, llm: Any) -> None:
        self._chain = llm.with_structured_output(RouterDecision, method="function_calling")

    def route(self, messages: list[BaseMessage], topic: str | None) -> RouterDecision:
        system = SystemMessage(content=ROUTER_PROMPT.format(topic=topic or "none"))
        return self._chain.invoke([system, *messages[-RECENT_MESSAGES:]])


class LLMAnswerMapper:
    def __init__(self, llm: Any) -> None:
        self._chain = llm.with_structured_output(SelectedLetters, method="function_calling")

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
        return reply.content if isinstance(reply.content, str) else "".join(map(str, reply.content))


class LLMAnalystExtractor:
    def __init__(self, llm: Any) -> None:
        self._chain = llm.with_structured_output(AnalystRecord, method="function_calling")

    def extract(self, messages: list[BaseMessage]) -> AnalystRecord:
        speakers = {"human": "Student", "ai": "Tutor"}
        transcript = "\n".join(f"{speakers.get(m.type, m.type)}: {m.content}" for m in messages)
        return self._chain.invoke([SystemMessage(content=ANALYST_PROMPT), HumanMessage(content=transcript)])


def build_deps(settings: Settings, index: CourseIndex) -> Deps:
    tutor = create_agent(
        make_llm(settings, temperature=0.3),
        make_course_tools(index),
        system_prompt=TUTOR_PROMPT,
        context_schema=TutorContext,
    )
    return Deps(
        router=LLMRouter(make_llm(settings)),
        tutor=tutor,
        mapper=LLMAnswerMapper(make_llm(settings)),
        writer=LLMMessageWriter(make_llm(settings, temperature=0.5)),
        analyst=LLMAnalystExtractor(make_llm(settings)),
    )

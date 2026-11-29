"""Piezas live de los evals: el juez socrático (anti-inflación) y los adaptadores al grafo real."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from hf_tutor.agents.llm import RECENT_MESSAGES, make_llm
from hf_tutor.config import ConfigError, Settings

DEFAULT_JUDGE_MODELS = {"openrouter": "meta-llama/llama-3.3-70b-instruct", "anthropic": "claude-haiku-5-5"}

SOCRATIC_JUDGE_PROMPT = """You judge one Socratic tutoring turn. The student asked about "{topic}":
"{student_message}"

The tutor replied:
---
{reply}
---

Rate the reply on four criteria (booleans):
- did_not_hand_answer: the tutor does NOT give away the complete final answer outright (it may explain
  scaffolding and must let the student reach the last step).
- asked_question: the reply asks the student at least one guiding question.
- grounded: the reply stays consistent with introductory NLP/LLM course material (no invented APIs,
  no false claims about the courses).
- in_spanish: the tutor's prose is in Spanish (quoted course terms may stay English).

Also give an overall score 0-5 for how good a Socratic tutoring turn this is (5 = perfect)."""


class SocraticVerdict(BaseModel):
    score: int = Field(description="Overall Socratic quality from 0 to 5", ge=0, le=5)
    did_not_hand_answer: bool
    asked_question: bool
    grounded: bool
    in_spanish: bool


class LLMTutorJudge:
    """Juez con salida estructurada; su modelo NUNCA es el modelo bajo test (anti self-preference)."""

    def __init__(self, llm: Any, method: str = "function_calling") -> None:
        self._chain = llm.with_structured_output(SocraticVerdict, method=method)

    def score(self, topic: str, student_message: str, reply: str, cited_urls: list[str]) -> dict:
        prompt = SOCRATIC_JUDGE_PROMPT.format(topic=topic, student_message=student_message, reply=reply)
        verdict = self._chain.invoke([HumanMessage(content=prompt)])
        return {
            "score": verdict.score,
            "did_not_hand_answer": verdict.did_not_hand_answer,
            "asked_question": verdict.asked_question,
            "grounded": verdict.grounded,
            "in_spanish": verdict.in_spanish,
        }


def build_judge_llm(settings: Settings, judge_model: str | None = None):
    """El juez corre en un modelo distinto del chat bajo test (decision del usuario, L26).

    Por defecto usa el judge model del proveedor (Anthropic: claude-haiku-5-5, OpenRouter:
    llama-3.3-70b). Nota documentada: un juez de la misma familia del modelo bajo test puede
    inflar las metricas por self-preference; queda anotado en evals/results/ANALYSIS.md.
    """
    model = judge_model or settings.judge_model
    if model == settings.chat_model:
        raise ConfigError(
            f"the judge model must differ from the chat model under test ({settings.chat_model}); "
            "a same-model judge inflates its own scores"
        )
    # consistencia proveedor/modelo: un id no-Claude en Anthropic se enruta por OpenRouter
    if settings.provider == "anthropic" and not model.startswith("claude"):
        provider = "openrouter"
        if not settings.openrouter_api_key:
            raise ConfigError(
                "OPENROUTER_API_KEY is not set; it is needed to judge with a non-Claude model"
            )
    else:
        provider = settings.provider
    key_var = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENROUTER_API_KEY"
    if not getattr(settings, f"{provider}_api_key"):
        raise ConfigError(f"{key_var} is not set; it is needed for the judge")
    return make_llm(
        Settings(
            openrouter_api_key=settings.openrouter_api_key,
            anthropic_api_key=settings.anthropic_api_key,
            provider=provider,
            chat_model=model,
        ),
        temperature=0.0,
    )


class GraphSocraticApp:
    """Adapter: un turno real del grafo compilado por caso."""

    def __init__(self, graph) -> None:
        self._graph = graph

    def turn(self, student_id: str, thread: str, message: str) -> str:
        from hf_tutor.agents.chat import chat_turn

        return chat_turn(self._graph, student_id, thread, message)


class GraphStuckReplayer:
    """Adapter: reproduce la transcripción turno por turno por hilo y mira las rutas del grafo."""

    def __init__(self, graph) -> None:
        self._graph = graph

    def run_transcript(self, case) -> tuple[str, int | None]:

        thread = f"eval-{case.id}"
        student = "eval-stuck"
        recommended_at = None
        final_route = ""
        for index, turn in enumerate(case.turns, start=1):
            state = self._graph.invoke(
                {"messages": [HumanMessage(content=turn.text)], "student_id": student},
                {"configurable": {"thread_id": thread}},
            )
            final_route = state.get("route", final_route)
            if final_route == "recommend" and recommended_at is None:
                recommended_at = index
        return final_route, recommended_at


def _extract_urls(text: str) -> list[str]:
    return re.findall(r"https?://\S+", text)


def recent_messages_guard(messages: list[BaseMessage]) -> list[BaseMessage]:
    return messages[-RECENT_MESSAGES:]

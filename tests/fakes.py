"""Dobles de test deterministas compartidos entre módulos de test."""

from __future__ import annotations

import hashlib
import math
import re


class HashingEmbedder:
    """Embedder bolsa-de-palabras con hashing: textos que comparten palabras dan vectores similares."""

    def __init__(self, dims: int = 128) -> None:
        self.dims = dims

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeRouter:
    """Devuelve los RouterDecisions encolados; hace fallar el test si se lo llama con la cola vacía."""

    def __init__(self, *decisions) -> None:
        self.queue = list(decisions)
        self.calls: list[dict] = []

    def route(self, messages, topic):
        self.calls.append({"messages": list(messages), "topic": topic})
        assert self.queue, "router was called but no decision was queued"
        return self.queue.pop(0)


class FakeTutor:
    """Hace de runnable de create_agent: registra los inputs y agrega una respuesta prefijada."""

    def __init__(self, reply: str = "tutor reply") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def invoke(self, payload, *, context=None):
        from langchain_core.messages import AIMessage

        self.calls.append({"messages": list(payload["messages"]), "context": context})
        return {"messages": [*payload["messages"], AIMessage(content=self.reply)]}


class FakeMapper:
    def __init__(self, *answers: list[int]) -> None:
        self.queue = list(answers)
        self.calls: list[dict] = []

    def map(self, question, choices, text):
        self.calls.append({"question": question, "choices": list(choices), "text": text})
        assert self.queue, "mapper was called but no answer was queued"
        return self.queue.pop(0)


class FakeWriter:
    def __init__(
        self, redirect_reply: str = "I can only help with the course topics.", redirect_error=None
    ) -> None:
        self.redirect_reply = redirect_reply
        self.redirect_error = redirect_error
        self.intro_calls: list[dict] = []
        self.redirect_calls: list[list] = []

    def recommendation_intro(self, messages, topic):
        self.intro_calls.append({"messages": list(messages), "topic": topic})
        return "Let's revisit some earlier material."

    def redirect(self, messages):
        self.redirect_calls.append(list(messages))
        if self.redirect_error is not None:
            raise self.redirect_error
        return self.redirect_reply


class FakeExtractor:
    def __init__(self, record=None, error: Exception | None = None) -> None:
        self.record = record
        self.error = error
        self.calls: list[list] = []

    def extract(self, messages):
        from hf_tutor.agents.interfaces import AnalystRecord

        self.calls.append(list(messages))
        if self.error is not None:
            raise self.error
        return self.record or AnalystRecord()


class FakeStructuredLLM:
    """Chat-model doble que cubre `with_structured_output` y `invoke` plano."""

    def __init__(self, *outputs) -> None:
        self.outputs = list(outputs)
        self.schema = None
        self.method = None
        self.prompts: list[list] = []

    def with_structured_output(self, schema, *, method="function_calling", **_):
        self.schema = schema
        self.method = method
        return self

    def invoke(self, prompt, *_, **__):
        from langchain_core.messages import AIMessage

        self.prompts.append(list(prompt))
        output = self.outputs.pop(0)
        return AIMessage(content=output) if isinstance(output, str) else output


def tool_calling_model(*messages):
    """GenericFakeChatModel que acepta `bind_tools`, para los tests de create_agent."""
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class ToolCallingFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return ToolCallingFake(messages=iter(messages))


class FakeTranslator:
    """Traduce deterministamente para los tests: agrega un sufijo visible."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def translate(self, question: str, choices: list[str]) -> tuple[str, list[str]]:
        self.calls.append(question)
        return f"{question} (traducida)", [f"{choice} traducida" for choice in choices]


class FailingTranslator:
    def translate(self, question: str, choices: list[str]) -> tuple[str, list[str]]:
        raise RuntimeError("translation service down")


class FakeReporter:
    """Doble del TeacherReporter: decisión fija y publicación registrada."""

    def __init__(self, should: bool = True) -> None:
        self.should = should
        self.published: list[str] = []

    def should_update(self, messages, exam_result, recommended) -> bool:
        return self.should

    def publish(self, markdown: str) -> str:
        self.published.append(markdown)
        return "drive-file-id-1"


class RaisingReporter(FakeReporter):
    def publish(self, markdown: str) -> str:
        raise RuntimeError("gwscli not found")

"""Deterministic test doubles shared across test modules."""

from __future__ import annotations

import hashlib
import math
import re


class HashingEmbedder:
    """Bag-of-words hashing embedder: texts sharing words get similar vectors."""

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
    """Returns queued RouterDecisions; fails the test when called with an empty queue."""

    def __init__(self, *decisions) -> None:
        self.queue = list(decisions)
        self.calls: list[dict] = []

    def route(self, messages, topic):
        self.calls.append({"messages": list(messages), "topic": topic})
        assert self.queue, "router was called but no decision was queued"
        return self.queue.pop(0)


class FakeTutor:
    """Stands in for the create_agent runnable: records inputs and appends a canned reply."""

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
    """Chat-model double covering `with_structured_output` and plain `invoke`."""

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
    """GenericFakeChatModel that accepts `bind_tools`, for create_agent tests."""
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class ToolCallingFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return ToolCallingFake(messages=iter(messages))

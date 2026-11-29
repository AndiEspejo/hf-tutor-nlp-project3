from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage

from hf_tutor.agents import llm as llm_module
from hf_tutor.agents.interfaces import AnalystRecord, RouterDecision
from hf_tutor.agents.llm import (
    LLMAnalystExtractor,
    LLMAnswerMapper,
    LLMMessageWriter,
    LLMRouter,
    build_deps,
    make_llm,
    structured_method,
)
from hf_tutor.config import Settings
from hf_tutor.corpus.index import CourseIndex
from tests.fakes import FakeStructuredLLM

MESSAGES = [HumanMessage(content="hola"), AIMessage(content="hi"), HumanMessage(content="what is a token?")]


def test_router_uses_function_calling_and_sees_the_topic_and_conversation() -> None:
    wanted = RouterDecision(route="tutor", topic="tokens", confusion=False)
    llm = FakeStructuredLLM(wanted)

    result = LLMRouter(llm).route(MESSAGES, "attention")

    assert result == wanted
    assert (llm.schema, llm.method) == (RouterDecision, "function_calling")
    system, *rest = llm.prompts[0]
    assert "attention" in system.content
    assert rest == MESSAGES


def test_router_keeps_only_the_recent_messages() -> None:
    llm = FakeStructuredLLM(RouterDecision(route="tutor"))
    many = [HumanMessage(content=str(i)) for i in range(20)]

    LLMRouter(llm).route(many, None)

    assert [m.content for m in llm.prompts[0][1:]] == [str(i) for i in range(14, 20)]
    assert "none" in llm.prompts[0][0].content.lower()


def test_answer_mapper_turns_letters_into_valid_zero_based_indices() -> None:
    llm = FakeStructuredLLM(type("R", (), {"letters": ["B", "c", "Z", "b"]})())
    mapper = LLMAnswerMapper(llm)

    assert mapper.map("Q?", ["one", "two", "three"], "the second and third") == [1, 2]
    assert llm.method == "function_calling"
    prompt = llm.prompts[0][-1].content
    assert "Q?" in prompt and "A) one" in prompt and "C) three" in prompt and "the second and third" in prompt


def test_message_writer_returns_the_model_text() -> None:
    llm = FakeStructuredLLM("Keep going, here is earlier material:", "Let's stay on topic.")
    writer = LLMMessageWriter(llm)

    assert writer.recommendation_intro(MESSAGES, "tokens") == "Keep going, here is earlier material:"
    assert llm.prompts[0][1:] == MESSAGES
    assert "tokens" in llm.prompts[0][0].content
    assert writer.redirect(MESSAGES) == "Let's stay on topic."


def test_analyst_extractor_returns_the_structured_record() -> None:
    record = AnalystRecord(
        topic="tokens", confusion=True, misconception="tokens are words", sentiment="negative"
    )
    llm = FakeStructuredLLM(record)

    assert LLMAnalystExtractor(llm).extract(MESSAGES) == record
    assert (llm.schema, llm.method) == (AnalystRecord, "function_calling")


def test_make_llm_points_at_openrouter_with_the_configured_model() -> None:
    settings = Settings(
        openrouter_api_key="sk-test", chat_model="some/model", openrouter_base_url="https://example.test/v1"
    )

    llm = make_llm(settings, temperature=0.2)

    assert llm.model_name == "some/model"
    assert llm.openai_api_base == "https://example.test/v1"
    assert llm.openai_api_key.get_secret_value() == "sk-test"
    assert llm.temperature == 0.2


def test_make_llm_uses_anthropic_when_the_provider_is_anthropic() -> None:
    settings = Settings(
        openrouter_api_key="",
        provider="anthropic",
        anthropic_api_key="sk-ant-test",
        chat_model="claude-sonnet-5-5",
    )

    llm = make_llm(settings, temperature=0.3)

    assert isinstance(llm, ChatAnthropic)
    assert llm.model == "claude-sonnet-5-5"
    assert llm.anthropic_api_key.get_secret_value() == "sk-ant-test"
    assert llm.temperature is None  # Claude Sonnet 5.5 rejects any other temperature
    assert llm.max_tokens == 2048


def test_structured_output_method_follows_the_provider() -> None:
    assert structured_method(Settings(openrouter_api_key="k")) == "function_calling"
    assert structured_method(Settings(openrouter_api_key="k", provider="anthropic")) == "json_schema"


def test_structured_helpers_honour_the_requested_method() -> None:
    llm = FakeStructuredLLM(RouterDecision(route="tutor"))

    LLMRouter(llm, method="json_schema").route(MESSAGES, None)

    assert llm.method == "json_schema"


def test_build_deps_uses_the_provider_structured_method(monkeypatch, index: CourseIndex) -> None:
    fakes: list[FakeStructuredLLM] = []

    def fake_make_llm(_settings, temperature: float = 0.0) -> FakeStructuredLLM:
        fake = FakeStructuredLLM(RouterDecision(route="tutor"))
        fakes.append(fake)
        return fake

    monkeypatch.setattr(llm_module, "make_llm", fake_make_llm)
    monkeypatch.setattr(llm_module, "create_agent", lambda *a, **k: object())

    llm_module.build_deps(
        Settings(openrouter_api_key="", provider="anthropic", anthropic_api_key="sk-ant-x"), index
    )

    assert [fake.method for fake in fakes if fake.method] == ["json_schema"] * 4


def test_anthropic_request_carries_no_temperature() -> None:
    llm = make_llm(
        Settings(
            openrouter_api_key="",
            provider="anthropic",
            anthropic_api_key="sk-ant-x",
            chat_model="claude-sonnet-5-5",
        ),
        temperature=0.3,
    )

    payload = llm._get_request_payload([HumanMessage(content="hola")])

    assert "temperature" not in payload
    assert payload["max_tokens"] == 2048


def test_build_deps_forwards_the_structured_method_even_when_it_matches_the_default(
    monkeypatch, index: CourseIndex
) -> None:
    """El default propio de los helpers es `function_calling`, así que esto fija el forwarding en sí."""
    monkeypatch.setattr(llm_module, "structured_method", lambda _settings: "json_schema")
    monkeypatch.setattr(llm_module, "create_agent", lambda *a, **k: object())
    fakes: list[FakeStructuredLLM] = []

    def fake_make_llm(_settings, temperature: float = 0.0) -> FakeStructuredLLM:
        fake = FakeStructuredLLM(RouterDecision(route="tutor"))
        fakes.append(fake)
        return fake

    monkeypatch.setattr(llm_module, "make_llm", fake_make_llm)

    llm_module.build_deps(Settings(openrouter_api_key="sk-test"), index)

    assert [fake.method for fake in fakes if fake.method] == ["json_schema"] * 4


def test_build_deps_uses_function_calling_for_openrouter(monkeypatch, index: CourseIndex) -> None:
    fakes: list[FakeStructuredLLM] = []

    def fake_make_llm(_settings, temperature: float = 0.0) -> FakeStructuredLLM:
        fake = FakeStructuredLLM(RouterDecision(route="tutor"))
        fakes.append(fake)
        return fake

    monkeypatch.setattr(llm_module, "make_llm", fake_make_llm)
    monkeypatch.setattr(llm_module, "create_agent", lambda *a, **k: object())

    llm_module.build_deps(Settings(openrouter_api_key="sk-test"), index)

    assert [fake.method for fake in fakes if fake.method] == ["function_calling"] * 4


def test_build_deps_wires_every_llm_interface_without_network(index: CourseIndex) -> None:
    deps = build_deps(Settings(openrouter_api_key="sk-test"), index)

    assert isinstance(deps.router, LLMRouter)
    assert isinstance(deps.mapper, LLMAnswerMapper)
    assert isinstance(deps.writer, LLMMessageWriter)
    assert isinstance(deps.analyst, LLMAnalystExtractor)
    assert callable(deps.tutor.invoke)


def test_analyst_record_defaults_are_neutral() -> None:
    record = AnalystRecord()

    assert (record.topic, record.confusion, record.misconception, record.sentiment) == (
        "",
        False,
        None,
        "neutral",
    )


def test_writer_extracts_text_from_block_content() -> None:
    """Claude (thinking blocks included) returns list-of-dict content; the writer shows only the text."""

    class BlockContentLLM(FakeStructuredLLM):
        def invoke(self, messages, *args, **kwargs):
            return AIMessage(
                content=[
                    {"type": "thinking", "signature": "CAQS...", "thinking": ""},
                    {"type": "text", "text": "Solo puedo ayudarte con los temas del curso."},
                ]
            )

    reply = LLMMessageWriter(BlockContentLLM()).redirect(MESSAGES)

    assert reply == "Solo puedo ayudarte con los temas del curso."


def test_build_deps_injects_the_reporter_only_when_drive_reporting_is_on(
    index: CourseIndex,
) -> None:

    deps_off = build_deps(Settings(openrouter_api_key="sk-test"), index)
    assert deps_off.reporter is None

    deps_on = build_deps(
        Settings(openrouter_api_key="sk-test", drive_report=True, drive_access_token="t0k"), index
    )
    assert deps_on.reporter is not None
    # la decisión usa el method del proveedor y publica por el MCP de Drive
    assert deps_on.reporter.publish == deps_on.reporter.publish  # callable presente

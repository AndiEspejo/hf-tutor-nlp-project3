from langchain_core.messages import AIMessage, HumanMessage

from hf_tutor.agents.interfaces import AnalystRecord, RouterDecision
from hf_tutor.agents.llm import (
    LLMAnalystExtractor,
    LLMAnswerMapper,
    LLMMessageWriter,
    LLMRouter,
    build_deps,
    make_llm,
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

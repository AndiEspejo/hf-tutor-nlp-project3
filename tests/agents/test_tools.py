from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from hf_tutor.agents.interfaces import TutorContext
from hf_tutor.agents.tools import make_course_tools
from hf_tutor.corpus.index import CourseIndex
from tests.fakes import tool_calling_model


def tools_by_name(index: CourseIndex) -> dict:
    return {t.name: t for t in make_course_tools(index)}


def call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def run_agent(index: CourseIndex, model_messages: list[AIMessage], position: int | None) -> dict:
    agent = create_agent(
        tool_calling_model(*model_messages),
        make_course_tools(index),
        system_prompt="test",
        context_schema=TutorContext,
    )
    return agent.invoke(
        {"messages": [HumanMessage(content="help")]}, context=TutorContext(topic_position=position)
    )


def test_the_tutor_gets_exactly_the_two_course_tools(index: CourseIndex) -> None:
    assert set(tools_by_name(index)) == {"search_course", "search_earlier_lessons"}


def test_search_course_returns_excerpts_with_section_title_and_url(index: CourseIndex) -> None:
    output = run_agent(
        index,
        [call("search_course", {"query": "attention mechanism transformer"}), AIMessage(content="done")],
        None,
    )

    tool_message = next(m for m in output["messages"] if isinstance(m, ToolMessage))
    assert "How transformers work" in tool_message.content
    assert "https://huggingface.co/learn/llm-course/chapter1/4" in tool_message.content
    assert "attention mechanism inside transformer models" in tool_message.content
    assert output["messages"][-1].content == "done"


def test_search_course_can_be_limited_to_one_course(index: CourseIndex) -> None:
    output = run_agent(
        index,
        [
            call("search_course", {"query": "tools calculator", "course": "llm-course"}),
            AIMessage(content="done"),
        ],
        None,
    )

    content = next(m for m in output["messages"] if isinstance(m, ToolMessage)).content
    assert "agents-course" not in content
    assert "llm-course" in content


def test_search_earlier_lessons_only_returns_material_before_the_topic_position(index: CourseIndex) -> None:
    output = run_agent(
        index,
        [call("search_earlier_lessons", {"query": "agent tools calculator"}), AIMessage(content="done")],
        10_030,
    )

    content = next(m for m in output["messages"] if isinstance(m, ToolMessage)).content
    assert "https://huggingface.co/learn/agents-course/unit1/tools" in content
    assert "unit2/tools-deep" not in content


def test_search_earlier_lessons_without_a_known_position_says_so(index: CourseIndex) -> None:
    output = run_agent(
        index, [call("search_earlier_lessons", {"query": "tools"}), AIMessage(content="done")], None
    )

    content = next(m for m in output["messages"] if isinstance(m, ToolMessage)).content
    assert content == "No earlier lessons: the current topic is not placed in the curriculum yet."


def test_a_search_with_no_hits_reports_it(tmp_path) -> None:
    from hf_tutor.corpus.index import CourseIndex as Index
    from tests.fakes import HashingEmbedder

    empty = Index(tmp_path / "empty", HashingEmbedder())

    assert (
        tools_by_name(empty)["search_course"].invoke({"query": "anything"})
        == "No matching course material found."
    )

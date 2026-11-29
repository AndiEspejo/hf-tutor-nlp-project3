from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from hf_tutor.agents.chat import chat_turn, open_checkpointer, run_chat
from hf_tutor.agents.graph import build_graph
from hf_tutor.agents.interfaces import Deps, RouterDecision
from tests.fakes import FakeExtractor, FakeMapper, FakeRouter, FakeTutor, FakeWriter


def make_graph(index, quizzes, store):
    deps = Deps(
        router=FakeRouter(*[RouterDecision(route="tutor", topic="attention")] * 5),
        tutor=FakeTutor(),
        mapper=FakeMapper(),
        writer=FakeWriter(),
        analyst=FakeExtractor(),
    )
    return build_graph(deps, index, quizzes, store, checkpointer=InMemorySaver())


def test_chat_turn_returns_the_reply_text_and_keeps_the_thread(index, quizzes, store) -> None:
    graph = make_graph(index, quizzes, store)

    assert chat_turn(graph, "ana", "t1", "hello") == "tutor reply"
    chat_turn(graph, "ana", "t1", "again")

    values = graph.get_state({"configurable": {"thread_id": "t1"}}).values
    assert [m.content for m in values["messages"]] == ["hello", "tutor reply", "again", "tutor reply"]
    assert isinstance(values["messages"][0], HumanMessage)


def test_run_chat_loops_until_exit_and_skips_blank_lines(index, quizzes, store) -> None:
    graph = make_graph(index, quizzes, store)
    inputs = iter(["hello", "   ", "/exit", "never read"])
    output: list[str] = []

    run_chat(graph, "ana", "t9", read=lambda _prompt: next(inputs), write=output.append)

    assert output == [
        "Estudiante: ana | conversación: t9 | escribe /exit para salir",
        "tutor> tutor reply",
    ]
    assert next(inputs) == "never read"
    assert [e["thread_id"] for e in store.events("ana")] == ["t9"]


def test_run_chat_ends_cleanly_on_eof(index, quizzes, store) -> None:
    graph = make_graph(index, quizzes, store)

    def read(_prompt: str) -> str:
        raise EOFError

    output: list[str] = []
    run_chat(graph, "ana", "t9", read=read, write=output.append)

    assert output == ["Estudiante: ana | conversación: t9 | escribe /exit para salir"]
    assert store.events() == []


def test_open_checkpointer_creates_the_database_under_the_data_dir(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "checkpoints.sqlite"

    saver, conn = open_checkpointer(db)
    try:
        assert db.exists()
        assert saver.get_tuple({"configurable": {"thread_id": "none"}}) is None
    finally:
        conn.close()

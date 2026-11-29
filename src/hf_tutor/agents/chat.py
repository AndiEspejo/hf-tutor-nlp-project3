"""Sesión de chat interactiva: cableado desde settings hasta un grafo compilado, y el bucle de consola."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from hf_tutor.agents.analytics import AnalyticsStore
from hf_tutor.agents.graph import build_graph, message_text
from hf_tutor.agents.llm import build_deps
from hf_tutor.agents.quizzes import QuizBank
from hf_tutor.config import Settings
from hf_tutor.corpus.embeddings import Embedder
from hf_tutor.corpus.index import CourseIndex


class IndexNotBuiltError(RuntimeError):
    """Se lanza cuando el índice del curso todavía no fue construido."""


def open_checkpointer(path: Path) -> tuple[SqliteSaver, sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn), conn


def build_chat_graph(settings: Settings, embedder: Embedder, db_dir: Path | None = None):
    """Compila el grafo del tutor sobre el corpus ingerido; devuelve (grafo, almacén de analítica, close)."""
    index = CourseIndex(settings.chroma_dir, embedder)
    if index.count() == 0:
        raise IndexNotBuiltError("the course index is empty; run `hf-tutor ingest` first")
    state_dir = db_dir or settings.data_dir
    checkpointer, conn = open_checkpointer(state_dir / settings.checkpoint_db.name)
    store = AnalyticsStore(state_dir / settings.analytics_db.name)
    quizzes = QuizBank.load(settings.data_dir / "quizzes.jsonl")
    graph = build_graph(
        build_deps(settings, index),
        index,
        quizzes,
        store,
        checkpointer=checkpointer,
    )
    return graph, store, conn.close


def chat_turn(graph, student_id: str, thread_id: str, text: str) -> str:
    state = graph.invoke(
        {"messages": [HumanMessage(content=text)], "student_id": student_id},
        {"configurable": {"thread_id": thread_id}},
    )
    return message_text(state["messages"][-1].content)


def run_chat(
    graph,
    student_id: str,
    thread_id: str,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> None:
    write(f"Estudiante: {student_id} | conversación: {thread_id} | escribe /exit para salir")
    while True:
        try:
            line = read("tú> ")
        except (EOFError, KeyboardInterrupt):
            break
        text = line.strip()
        if text == "/exit":
            break
        if text:
            write(f"tutor> {chat_turn(graph, student_id, thread_id, text)}")

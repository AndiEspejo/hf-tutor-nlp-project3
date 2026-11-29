"""Página del estudiante: chat con el tutor."""

from __future__ import annotations

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from hf_tutor.agents.chat import chat_turn
from hf_tutor.agents.graph import message_text
from hf_tutor.agents.i18n import text
from hf_tutor.app.runtime import runtime_or_stop
from hf_tutor.app.view import exam_choices, lesson_links

DEFAULT_STUDENT = "student"


def render_student() -> None:
    graph = runtime_or_stop().graph

    # El estado del widget se limpia al cambiar de página; el id del estudiante vive fuera de él.
    st.sidebar.text_input(
        text("student_id"),
        value=st.session_state.get("student_id", DEFAULT_STUDENT),
        key="student_id_input",
        on_change=_persist_student_id,
    )
    student_id = st.session_state.get("student_id", DEFAULT_STUDENT)
    if st.session_state.get("thread_owner") != student_id:
        _new_thread(student_id)
    if st.sidebar.button(text("new_conversation")):
        _new_thread(student_id)
    thread_id = st.session_state["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}

    for message in graph.get_state(config).values.get("messages", []):
        if isinstance(message, HumanMessage):
            _show("user", message_text(message.content))
        elif isinstance(message, AIMessage):
            _show("assistant", message_text(message.content))

    if prompt := st.chat_input(text("chat_placeholder")):
        _show("user", prompt)
        try:
            with st.spinner("..."):
                reply = chat_turn(graph, student_id, thread_id, prompt)
        except Exception as exc:  # a failing LLM call must not surface as a traceback
            with st.chat_message("assistant"):
                st.error(text("turn_error", error=exc))
        else:
            _show("assistant", reply)

    _show_active_exam(graph.get_state(config).values.get("exam"))


def _persist_student_id() -> None:
    st.session_state["student_id"] = st.session_state["student_id_input"].strip() or DEFAULT_STUDENT


def _new_thread(student_id: str) -> None:
    st.session_state["thread_id"] = uuid.uuid4().hex[:8]
    st.session_state["thread_owner"] = student_id


def _show(role: str, content: str) -> None:
    with st.chat_message(role):
        st.markdown(content)
        if role == "assistant" and (links := lesson_links(content)):
            items = "\n".join(f"- [{label}]({url})" for label, url in links)
            st.markdown(f"**{text('cited_lessons')}**\n\n{items}")


def _show_active_exam(exam: dict | None) -> None:
    choices = exam_choices(exam)
    if choices is not None:
        st.sidebar.markdown(f"### {text('active_exam')}")
        st.sidebar.info(f"{choices}\n\n{text('active_exam_hint')}")

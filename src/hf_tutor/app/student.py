"""Student page: chat with the tutor."""

from __future__ import annotations

import uuid
from functools import partial

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from hf_tutor.agents.chat import chat_turn
from hf_tutor.agents.graph import message_text
from hf_tutor.agents.i18n import text
from hf_tutor.app.runtime import runtime_or_stop, settings_or_stop
from hf_tutor.app.view import exam_choices, lesson_links

DEFAULT_STUDENT = "student"


def render_student() -> None:
    language = settings_or_stop().language
    t = partial(text, language)
    graph = runtime_or_stop().graph

    student_id = (
        st.sidebar.text_input(t("student_id"), value=DEFAULT_STUDENT, key="student_id").strip()
        or DEFAULT_STUDENT
    )
    if st.session_state.get("thread_owner") != student_id:
        _new_thread(student_id)
    if st.sidebar.button(t("new_conversation")):
        _new_thread(student_id)
    thread_id = st.session_state["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}

    for message in graph.get_state(config).values.get("messages", []):
        if isinstance(message, HumanMessage):
            _show("user", message_text(message.content), t)
        elif isinstance(message, AIMessage):
            _show("assistant", message_text(message.content), t)

    if prompt := st.chat_input(t("chat_placeholder")):
        _show("user", prompt, t)
        try:
            with st.spinner("..."):
                reply = chat_turn(graph, student_id, thread_id, prompt)
        except Exception as exc:  # a failing LLM call must not surface as a traceback
            with st.chat_message("assistant"):
                st.error(t("turn_error", error=exc))
        else:
            _show("assistant", reply, t)

    _show_active_exam(graph.get_state(config).values.get("exam"), t)


def _new_thread(student_id: str) -> None:
    st.session_state["thread_id"] = uuid.uuid4().hex[:8]
    st.session_state["thread_owner"] = student_id


def _show(role: str, content: str, t) -> None:
    with st.chat_message(role):
        st.markdown(content)
        if role == "assistant" and (links := lesson_links(content)):
            items = "\n".join(f"- [{label}]({url})" for label, url in links)
            st.markdown(f"**{t('cited_lessons')}**\n\n{items}")


def _show_active_exam(exam: dict | None, t) -> None:
    choices = exam_choices(exam)
    if choices is not None:
        st.sidebar.markdown(f"### {t('active_exam')}")
        st.sidebar.info(f"{choices}\n\n{t('active_exam_hint')}")

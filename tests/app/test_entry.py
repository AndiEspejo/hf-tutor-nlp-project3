import pytest
from streamlit.testing.v1 import AppTest

from hf_tutor.app.view import exam_choices, lesson_links


def entry_script() -> None:
    from hf_tutor.app.streamlit_app import main

    main()


def pages_script() -> None:
    import streamlit as st

    from hf_tutor.app.streamlit_app import build_pages

    for language in ("es", "en"):
        st.session_state[language] = [(p.title, p.url_path) for p in build_pages(language)]


def test_the_app_has_a_student_and_a_teacher_page_named_per_language() -> None:
    at = AppTest.from_function(pages_script, default_timeout=30).run()

    assert not at.exception
    assert at.session_state["es"] == [("Estudiante", ""), ("Docente", "docente")]
    assert at.session_state["en"] == [("Student", ""), ("Teacher", "docente")]


def test_the_entry_point_opens_on_the_student_page(app_env) -> None:
    app_env.build_index()

    at = AppTest.from_function(entry_script, default_timeout=30).run()

    assert not at.exception
    assert at.chat_input.len == 1
    assert at.sidebar.button[0].label == "Nueva conversación"


def test_the_entry_point_shows_a_configuration_error_without_a_traceback(
    app_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TUTOR_LANGUAGE", "fr")

    at = AppTest.from_function(entry_script, default_timeout=30).run()

    assert not at.exception
    assert [e.value for e in at.error] == ["HF_TUTOR_LANGUAGE must be one of: es, en; got 'fr'"]


def test_lesson_links_extracts_unique_urls_without_trailing_punctuation() -> None:
    text = (
        "See https://huggingface.co/learn/llm-course/chapter1/4. Also (https://huggingface.co/learn/"
        "agents-course/unit1/tools), and again https://huggingface.co/learn/llm-course/chapter1/4!"
    )

    assert lesson_links(text) == [
        ("llm-course/chapter1/4", "https://huggingface.co/learn/llm-course/chapter1/4"),
        ("agents-course/unit1/tools", "https://huggingface.co/learn/agents-course/unit1/tools"),
    ]
    assert lesson_links("no links https://example.com/x here") == []


def test_exam_choices_lists_lettered_choices_only_while_awaiting_an_answer() -> None:
    exam = {
        "question": "Q?",
        "choices": [{"text": "one", "explain": "x"}, {"text": "two", "explain": "y"}],
        "awaiting_answer": True,
    }

    assert exam_choices(exam) == "**Q?**\n\n**A)** one\n\n**B)** two"
    assert exam_choices({**exam, "awaiting_answer": False}) is None
    assert exam_choices(None) is None

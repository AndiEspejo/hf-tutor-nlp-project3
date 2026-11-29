import pytest
from streamlit.testing.v1 import AppTest

from hf_tutor.agents.interfaces import RouterDecision
from hf_tutor.config import ConfigError, load_settings


def student_script() -> None:
    from hf_tutor.app.student import render_student

    render_student()


def run_app() -> AppTest:
    return AppTest.from_function(student_script, default_timeout=30).run()


def chat_texts(at: AppTest) -> list[tuple[str, str]]:
    return [(m.name, m.markdown[0].value) for m in at.chat_message]


def tutor_says(env, topic: str = "attention", route: str = "tutor", confusion: bool = False) -> None:
    env.deps.router.queue.append(RouterDecision(route=route, topic=topic, confusion=confusion))


def test_a_student_turn_renders_the_question_and_the_reply(app_env) -> None:
    app_env.build_index()
    app_env.deps.tutor.reply = "What do you think attention weighs?"
    tutor_says(app_env)
    at = run_app()

    at.chat_input[0].set_value("what is attention?").run()

    assert not at.exception and not at.error
    assert chat_texts(at) == [
        ("user", "what is attention?"),
        ("assistant", "What do you think attention weighs?"),
    ]
    event = app_env.store.events()[0]
    assert (event["student_id"], event["thread_id"], event["route"]) == (
        "student",
        at.session_state["thread_id"],
        "tutor",
    )


def test_history_comes_from_the_checkpoint_and_the_graph_is_built_once(app_env) -> None:
    app_env.build_index()
    tutor_says(app_env)
    tutor_says(app_env)
    at = run_app()

    at.chat_input[0].set_value("first").run()
    at.chat_input[0].set_value("second").run()

    assert [text for _, text in chat_texts(at)] == ["first", "tutor reply", "second", "tutor reply"]
    assert app_env.deps_built == 1


def test_the_student_id_from_the_sidebar_is_recorded_in_the_analytics(app_env) -> None:
    app_env.build_index()
    tutor_says(app_env)
    at = run_app()

    at.sidebar.text_input[0].set_value("ana").run()
    at.chat_input[0].set_value("hello").run()

    assert [e["student_id"] for e in app_env.store.events()] == ["ana"]


def test_changing_the_student_starts_a_fresh_conversation(app_env) -> None:
    app_env.build_index()
    tutor_says(app_env)
    at = run_app()
    at.chat_input[0].set_value("hello").run()
    assert at.chat_message.len == 2

    at.sidebar.text_input[0].set_value("ben").run()

    assert at.chat_message.len == 0


def test_new_conversation_clears_the_history_and_switches_thread(app_env) -> None:
    app_env.build_index()
    tutor_says(app_env)
    at = run_app()
    at.chat_input[0].set_value("hello").run()
    old_thread = at.session_state["thread_id"]
    assert at.chat_message.len == 2

    at.sidebar.button[0].click().run()

    assert at.sidebar.button[0].label == "Nueva conversación"
    assert at.chat_message.len == 0
    assert at.session_state["thread_id"] != old_thread
    assert not at.exception


def test_lessons_cited_in_a_reply_are_shown_as_links(app_env) -> None:
    app_env.build_index()
    app_env.deps.tutor.reply = (
        "Read https://huggingface.co/learn/llm-course/chapter1/4. and "
        "(https://huggingface.co/learn/agents-course/unit1/tools)."
    )
    tutor_says(app_env)
    at = run_app()

    at.chat_input[0].set_value("attention?").run()

    links = at.chat_message[1].markdown[-1].value
    assert links.startswith("**Lecciones citadas**")
    assert "- [llm-course/chapter1/4](https://huggingface.co/learn/llm-course/chapter1/4)" in links
    assert "- [agents-course/unit1/tools](https://huggingface.co/learn/agents-course/unit1/tools)" in links


def test_a_reply_without_urls_shows_no_links(app_env) -> None:
    app_env.build_index()
    tutor_says(app_env)
    at = run_app()

    at.chat_input[0].set_value("hello").run()

    assert at.chat_message[1].markdown.len == 1


def test_the_active_exam_question_is_shown_until_answered(app_env) -> None:
    app_env.build_index()
    tutor_says(app_env, "attention mechanism", route="exam")
    at = run_app()

    at.chat_input[0].set_value("quiz me").run()

    box = at.sidebar.info[0].value
    assert "What does the attention mechanism do?" in box
    assert "**A)** Compresses the vocabulary" in box
    assert "**B)** Weighs how relevant each token is to the others" in box
    assert "**C)** Stores the weights on disk" in box
    assert at.sidebar.markdown[-1].value == "### Examen activo"

    at.chat_input[0].set_value("b").run()

    assert at.sidebar.info.len == 0
    assert chat_texts(at)[-1][1].startswith("¡Correcto!")


def test_missing_api_key_shows_the_exact_error_and_no_traceback(
    app_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(ConfigError) as expected:
        load_settings(env_file=None)

    at = run_app()

    assert not at.exception
    assert [e.value for e in at.error] == [str(expected.value)]
    assert str(expected.value).startswith("OPENROUTER_API_KEY is not set")
    assert at.chat_input.len == 0


def test_empty_index_shows_the_ingest_hint_and_stops(app_env) -> None:
    at = run_app()

    assert not at.exception
    assert [e.value for e in at.error] == ["the course index is empty; run `hf-tutor ingest` first"]
    assert at.chat_input.len == 0


def test_a_failing_turn_is_reported_with_st_error_not_a_traceback(app_env) -> None:
    app_env.build_index()

    class BrokenRouter:
        def route(self, messages, topic):
            raise RuntimeError("boom")

    object.__setattr__(app_env.deps, "router", BrokenRouter())
    at = run_app()

    at.chat_input[0].set_value("hello").run()

    assert not at.exception
    assert [e.value for e in at.error] == ["No pude responder: boom"]


def switchable_script() -> None:
    """Cada run() de AppTest re-ejecuta el script, como al alternar páginas de Streamlit."""

    from hf_tutor.app.student import render_student

    render_student()


def test_the_student_id_and_conversation_survive_page_switches(app_env) -> None:
    app_env.build_index()
    tutor_says(app_env)
    at = AppTest.from_function(switchable_script, default_timeout=30).run()
    at.sidebar.text_input[0].set_value("ana").run()
    at.chat_input[0].set_value("hello").run()
    thread = at.session_state["thread_id"]
    assert at.chat_message.len == 2

    at.run()  # el usuario navega y vuelve: el script se re-ejecuta completo
    at.run()

    assert not at.exception
    assert at.sidebar.text_input[0].value == "ana"
    assert at.session_state["thread_id"] == thread
    assert at.chat_message.len == 2

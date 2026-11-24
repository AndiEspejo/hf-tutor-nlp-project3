from streamlit.testing.v1 import AppTest

from hf_tutor.agents.analytics import AnalyticsStore


def teacher_script() -> None:
    from hf_tutor.app.teacher import render_teacher

    render_teacher()


def run_app() -> AppTest:
    return AppTest.from_function(teacher_script, default_timeout=30).run()


def seed(store: AnalyticsStore) -> None:
    store.record(student_id="ana", thread_id="t1", route="tutor", topic="attention", confusion=True)
    store.record(
        student_id="ben",
        thread_id="t2",
        route="tutor",
        topic="Attention",
        confusion=True,
        misconception="attention is a database lookup",
    )
    store.record(
        student_id="ana",
        thread_id="t1",
        route="exam_grade",
        topic="attention",
        exam_quiz_id="q1",
        exam_correct=False,
    )
    store.record(
        student_id="ben",
        thread_id="t2",
        route="exam_grade",
        topic="attention",
        exam_quiz_id="q1",
        exam_correct=True,
    )
    store.record(
        student_id="ana",
        thread_id="t1",
        route="recommend",
        topic="tokenizers",
        recommended=[{"title": "Tokenizers", "url": "https://huggingface.co/learn/llm-course/chapter2/5"}],
    )


def test_teacher_page_renders_every_aggregate_from_the_store(app_env) -> None:
    seed(app_env.store)

    at = run_app()

    assert not at.exception and not at.error
    assert [h.value for h in at.subheader] == [
        "Actividad por estudiante",
        "Temas con más confusión",
        "Precisión en exámenes por tema",
        "Recomendaciones entregadas",
        "Errores conceptuales recientes",
    ]
    activity, confusion, accuracy, recommendations, misconceptions = (df.value for df in at.dataframe)
    assert dict(zip(activity["Estudiante"], activity["Eventos"], strict=True)) == {"ana": 3, "ben": 2}
    assert confusion.to_dict("records") == [{"Tema": "attention", "Confusiones": 2}]
    assert accuracy.to_dict("records") == [
        {"Tema": "attention", "Intentos": 2, "Aciertos": 1, "Precisión": 0.5}
    ]
    assert recommendations["Lección"].tolist() == ["Tokenizers"]
    assert recommendations["URL"].tolist() == ["https://huggingface.co/learn/llm-course/chapter2/5"]
    assert misconceptions["Error conceptual"].tolist() == ["attention is a database lookup"]
    assert [(m.label, m.value) for m in at.metric] == [("Eventos", "5"), ("Estudiantes", "2")]
    assert len(at.get("vega_lite_chart")) == 2


def test_student_filter_limits_every_aggregate_to_one_student(app_env) -> None:
    seed(app_env.store)
    at = run_app()
    assert at.selectbox[0].options == ["Todos", "ana", "ben"]

    at.selectbox[0].select("ben").run()

    assert not at.exception
    activity, confusion, accuracy, misconceptions = (df.value for df in at.dataframe)
    assert activity["Estudiante"].tolist() == ["ben"]
    assert confusion.to_dict("records") == [{"Tema": "attention", "Confusiones": 1}]
    assert accuracy["Aciertos"].tolist() == [1]
    assert misconceptions["Estudiante"].tolist() == ["ben"]
    assert [c.value for c in at.caption] == ["Todavía no hay recomendaciones."]
    assert [(m.label, m.value) for m in at.metric] == [("Eventos", "2"), ("Estudiantes", "1")]


def test_teacher_page_without_events_shows_the_empty_state(app_env) -> None:
    at = run_app()

    assert not at.exception
    assert [i.value for i in at.info] == [
        "Todavía no hay actividad de estudiantes. Cuando alguien converse con el tutor, "
        "aquí aparecerán los datos."
    ]
    assert at.dataframe.len == 0 and at.selectbox.len == 0


def test_teacher_page_needs_no_api_key(app_env, monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    seed(app_env.store)

    at = run_app()

    assert not at.exception and not at.error
    assert at.dataframe.len == 5


def test_teacher_labels_follow_the_language_setting(app_env, monkeypatch) -> None:
    monkeypatch.setenv("HF_TUTOR_LANGUAGE", "en")
    seed(app_env.store)

    at = run_app()

    assert at.subheader[0].value == "Activity per student"
    assert at.selectbox[0].options == ["All", "ana", "ben"]

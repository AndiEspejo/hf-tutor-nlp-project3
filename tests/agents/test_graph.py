import logging
import sqlite3
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from hf_tutor.agents.analytics import AnalyticsStore
from hf_tutor.agents.graph import build_graph
from hf_tutor.agents.interfaces import AnalystRecord, Deps, RouterDecision, TutorContext
from hf_tutor.agents.quizzes import QuizBank
from hf_tutor.corpus.index import CourseIndex
from tests.fakes import FakeExtractor, FakeMapper, FakeRouter, FakeTutor, FakeWriter

QUESTION_1 = (
    "Pregunta: What does the attention mechanism do?\n\n"
    "A) Compresses the vocabulary\n"
    "B) Weighs how relevant each token is to the others\n"
    "C) Stores the weights on disk\n\n"
    "Responde con la letra de tu respuesta."
)


def decision(route: str = "tutor", topic: str = "", confusion: bool = False) -> RouterDecision:
    return RouterDecision(route=route, topic=topic, confusion=confusion)


class Harness:
    def __init__(
        self,
        index,
        quizzes,
        store,
        *,
        router=None,
        mapper=None,
        extractor=None,
        checkpointer=None,
        writer=None,
        translator=None,
        reporter=None,
    ):
        self.router = router or FakeRouter()
        self.tutor = FakeTutor()
        self.mapper = mapper or FakeMapper()
        self.writer = writer or FakeWriter()
        self.extractor = extractor or FakeExtractor()
        self.store = store
        deps = Deps(
            router=self.router,
            tutor=self.tutor,
            mapper=self.mapper,
            writer=self.writer,
            analyst=self.extractor,
            translator=translator,
            reporter=reporter,
        )
        self.graph = build_graph(deps, index, quizzes, store, checkpointer=checkpointer or InMemorySaver())

    def say(self, text: str, thread: str = "t1", student: str = "ana") -> dict:
        return self.graph.invoke(
            {"messages": [HumanMessage(content=text)], "student_id": student},
            {"configurable": {"thread_id": thread}},
        )


@pytest.fixture()
def make(index: CourseIndex, quizzes: QuizBank, store: AnalyticsStore):
    def _make(**kwargs) -> Harness:
        return Harness(index, quizzes, store, **kwargs)

    return _make


def test_tutor_turn_resolves_the_topic_position_and_logs_an_event(make) -> None:
    h = make(
        router=FakeRouter(decision("tutor", "attention mechanism")),
        extractor=FakeExtractor(
            AnalystRecord(topic="attention", misconception="mixes up q and k", sentiment="neutral")
        ),
    )

    state = h.say("how does attention work?")

    assert state["messages"][-1] == AIMessage(content="tutor reply", id=state["messages"][-1].id)
    assert [m.content for m in state["messages"]] == ["how does attention work?", "tutor reply"]
    assert (state["route"], state["topic"], state["topic_position"], state["struggle"]) == (
        "tutor",
        "attention mechanism",
        4,
        0,
    )
    assert state["student_id"] == "ana"
    assert h.tutor.calls[0]["context"] == TutorContext(topic_position=4)
    assert [m.content for m in h.tutor.calls[0]["messages"]] == ["how does attention work?"]
    assert h.router.calls[0]["topic"] is None
    (event,) = h.store.events()
    assert (event["student_id"], event["thread_id"], event["route"]) == ("ana", "t1", "tutor")
    assert (event["topic"], event["confusion"], event["misconception"]) == (
        "attention",
        False,
        "mixes up q and k",
    )
    assert event["exam_quiz_id"] is None and event["recommended"] == []


def test_the_analyst_sees_the_turn_messages_including_the_reply(make) -> None:
    h = make(router=FakeRouter(decision("tutor", "attention mechanism")))

    h.say("how does attention work?")

    assert [m.content for m in h.extractor.calls[0]] == ["how does attention work?", "tutor reply"]


def test_second_consecutive_confusion_recommends_earlier_lessons_and_resets_struggle(make) -> None:
    h = make(
        router=FakeRouter(
            decision("tutor", "agent tools calculator search schema", confusion=True),
            decision("tutor", "agent tools calculator search schema", confusion=True),
        ),
        extractor=FakeExtractor(AnalystRecord(confusion=True)),
    )

    first = h.say("tools confuse me")
    second = h.say("I still don't get tools")

    assert first["route"] == "tutor" and first["struggle"] == 1
    assert len(h.tutor.calls) == 1
    assert second["route"] == "recommend" and second["struggle"] == 0
    assert second["topic_position"] == 10_030
    reply = second["messages"][-1].content
    assert reply.startswith("Let's revisit some earlier material.\n")
    assert "- What are tools (Unit): https://huggingface.co/learn/agents-course/unit1/tools" in reply
    assert "Tool schemas" not in reply
    assert [r["url"] for r in second["recommended"]] == [
        line.split(": ", 1)[1] for line in reply.splitlines() if line.startswith("- ")
    ]
    assert h.writer.intro_calls[0]["topic"] == "agent tools calculator search schema"
    first_event, second_event = h.store.events("ana")
    assert first_event["recommended"] == []
    assert second_event["route"] == "recommend" and second_event["confusion"] is True
    assert {r["title"] for r in second_event["recommended"]} <= {
        "What are tools",
        "Thought Action Observation",
        "Tokenizers",
        "How transformers work",
    }
    assert [r["student_id"] for r in h.store.recommendations()] == ["ana"] * len(second_event["recommended"])


def test_a_clear_tutor_turn_resets_the_struggle_counter(make) -> None:
    h = make(
        router=FakeRouter(
            decision("tutor", "attention mechanism", confusion=True),
            decision("tutor", "attention mechanism"),
            decision("tutor", "attention mechanism", confusion=True),
        )
    )

    assert [h.say(text)["struggle"] for text in ["huh", "ah ok", "wait again"]] == [1, 0, 1]
    assert len(h.tutor.calls) == 3


def test_recommend_route_without_a_known_topic_position_searches_the_whole_course(make) -> None:
    h = make(router=FakeRouter(decision("recommend", "")))

    state = h.say("what should I review?")

    assert state["route"] == "recommend"
    assert state["topic_position"] is None
    assert len(state["recommended"]) == 3
    assert h.writer.intro_calls[0]["topic"] == "what should I review?"


def test_recommend_with_no_matching_material_says_so_without_the_writer(make, tmp_path) -> None:
    empty = CourseIndexFactory.empty(tmp_path)
    h = Harness(
        empty,
        QuizBank([]),
        AnalyticsStore(tmp_path / "x.sqlite"),
        router=FakeRouter(decision("recommend", "x")),
    )

    state = h.say("help")

    assert (
        state["messages"][-1].content
        == "No encontré material previo sobre este tema; sigamos con la lección actual."
    )
    assert state["recommended"] == []
    assert h.writer.intro_calls == []


class CourseIndexFactory:
    @staticmethod
    def empty(tmp_path: Path) -> CourseIndex:
        from tests.fakes import HashingEmbedder

        return CourseIndex(tmp_path / "empty-chroma", HashingEmbedder())


def test_off_topic_redirects_without_the_tutor_or_retrieval(make) -> None:
    h = make(router=FakeRouter(decision("off_topic", "football", confusion=True)))

    state = h.say("who won the match?")

    assert state["messages"][-1].content == "I can only help with the course topics."
    assert state["route"] == "off_topic"
    assert state["topic_position"] is None
    assert state["struggle"] == 0
    assert h.tutor.calls == [] and h.mapper.calls == []
    assert [m.content for m in h.writer.redirect_calls[0]] == ["who won the match?"]
    (event,) = h.store.events()
    assert event["route"] == "off_topic"


def test_exam_ask_presents_the_nearest_gold_question_as_lettered_choices(make) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")))

    state = h.say("quiz me on attention")

    assert state["messages"][-1].content == QUESTION_1
    assert state["route"] == "exam_ask"
    exam = state["exam"]
    assert exam["quiz_id"] == "llm-course:chapter1/7:0"
    assert exam["awaiting_answer"] is True
    assert exam["correct"] == [1]
    assert exam["question"] == "What does the attention mechanism do?"
    assert [c["text"] for c in exam["choices"]][0] == "Compresses the vocabulary"
    assert state["topic_position"] == 7
    assert state["asked_quiz_ids"] == ["llm-course:chapter1/7:0"]
    (event,) = h.store.events()
    assert (event["route"], event["exam_quiz_id"], event["exam_correct"]) == (
        "exam_ask",
        "llm-course:chapter1/7:0",
        None,
    )


def test_multi_answer_questions_say_select_all(make) -> None:
    h = make(router=FakeRouter(decision("exam", "tokenizers")))

    state = h.say("exam on tokenizers please")

    assert state["messages"][-1].content.endswith(
        "Responde con las letras de todas las respuestas correctas (selecciona todas las que apliquen)."
    )
    assert state["exam"]["correct"] == [0, 2]


def test_exam_without_a_topic_uses_the_unit_title_as_topic(make) -> None:
    h = make(router=FakeRouter(decision("exam", "")))

    state = h.say("give me an exam")

    assert state["topic"] == "Unit of chapter1/7"
    assert state["exam"]["quiz_id"] == "llm-course:chapter1/7:0"


def test_asking_again_picks_a_different_question(make) -> None:
    h = make(
        router=FakeRouter(decision("exam", "attention mechanism"), decision("exam", "attention mechanism"))
    )

    first = h.say("quiz me")
    h.say("a")
    second = h.say("quiz me again")

    assert first["exam"]["quiz_id"] != second["exam"]["quiz_id"]
    assert second["asked_quiz_ids"] == [first["exam"]["quiz_id"], second["exam"]["quiz_id"]]


def test_exam_without_questions_says_so(tmp_path: Path, index: CourseIndex, store: AnalyticsStore) -> None:
    h = Harness(index, QuizBank([]), store, router=FakeRouter(decision("exam", "attention")))

    state = h.say("quiz me")

    assert (
        state["messages"][-1].content
        == "Todavía no hay preguntas de examen disponibles; ejecuta `hf-tutor ingest` primero."
    )
    assert state["exam"] is None


def test_correct_letter_is_graded_with_gold_feedback_and_skips_the_router(make) -> None:
    h = make(
        router=FakeRouter(decision("exam", "attention mechanism"), decision("tutor", "x", confusion=True))
    )
    h.say("quiz me on attention")
    h.router.queue.clear()  # the next turn must not call the router at all

    state = h.say("b")

    assert state["messages"][-1].content == (
        "¡Correcto!\n\nExplicación del curso (en inglés):\nB) Right: attention scores token relevance."
    )
    assert state["route"] == "exam_grade"
    assert state["exam"] is None
    assert state["exam_result"] == {"quiz_id": "llm-course:chapter1/7:0", "correct": True}
    assert state["struggle"] == 0
    assert len(h.router.calls) == 1
    assert h.mapper.calls == [] and h.tutor.calls == []
    ask, grade = h.store.events()
    assert (grade["route"], grade["exam_quiz_id"], grade["exam_correct"]) == (
        "exam_grade",
        "llm-course:chapter1/7:0",
        True,
    )
    assert grade["topic"] == "attention mechanism"


def test_wrong_answer_shows_feedback_for_the_choice_and_the_right_answer_and_adds_struggle(make) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")))
    h.say("quiz me")

    state = h.say("A")

    assert state["messages"][-1].content == (
        "No del todo.\n\nExplicación del curso (en inglés):\n"
        "A) Attention does not touch the vocabulary.\n\n"
        "Respuesta correcta: B\nB) Right: attention scores token relevance."
    )
    assert state["struggle"] == 1
    assert state["exam_result"]["correct"] is False
    assert h.store.events()[-1]["exam_correct"] is False


def test_correct_answer_resets_the_struggle_counter(make) -> None:
    h = make(
        router=FakeRouter(decision("exam", "attention mechanism"), decision("exam", "attention mechanism"))
    )
    h.say("quiz me")
    assert h.say("a")["struggle"] == 1
    h.say("again")

    assert h.say("a c")["struggle"] == 0


def test_multi_answer_letters_are_graded_as_a_set(make) -> None:
    h = make(router=FakeRouter(decision("exam", "tokenizers")))
    h.say("exam on tokenizers")

    state = h.say("A y C")

    assert state["messages"][-1].content == (
        "¡Correcto!\n\nExplicación del curso (en inglés):\n"
        "A) Normalization cleans the text first.\n"
        "C) Splitting into words happens before the model."
    )
    assert state["exam_result"]["correct"] is True


def test_partial_multi_answer_is_wrong_and_reveals_the_missing_choice(make) -> None:
    h = make(router=FakeRouter(decision("exam", "tokenizers")))
    h.say("exam on tokenizers")

    state = h.say("a")

    assert state["messages"][-1].content == (
        "No del todo.\n\nExplicación del curso (en inglés):\n"
        "A) Normalization cleans the text first.\n\n"
        "Respuesta correcta: A, C\nC) Splitting into words happens before the model."
    )
    assert state["struggle"] == 1


def test_free_text_answers_are_mapped_by_the_llm(make) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")), mapper=FakeMapper([1]))
    h.say("quiz me")

    state = h.say("it scores how relevant tokens are")

    assert h.mapper.calls == [
        {
            "question": "What does the attention mechanism do?",
            "choices": [
                "Compresses the vocabulary",
                "Weighs how relevant each token is to the others",
                "Stores the weights on disk",
            ],
            "text": "it scores how relevant tokens are",
        }
    ]
    assert state["messages"][-1].content.startswith("¡Correcto!")


def test_an_unmappable_answer_asks_again_and_keeps_the_exam_open(make) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")), mapper=FakeMapper([], [9]))
    h.say("quiz me")

    for text in ["hmm no idea", "something odd"]:
        state = h.say(text)
        assert state["messages"][-1].content == (
            "No pude saber qué opción elegiste. "
            'Responde con una letra (A-C) o escribe "saltar" para dejar esta pregunta.'
        )
        assert state["exam"]["awaiting_answer"] is True
        assert state["struggle"] == 0
        assert state["exam_result"] is None
    assert h.store.events()[-1]["exam_correct"] is None


@pytest.mark.parametrize("text", ["skip", "/skip", " Skip "])
def test_skip_closes_the_exam_without_grading(make, text: str) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")))
    h.say("quiz me")

    state = h.say(text)

    assert state["messages"][-1].content == "De acuerdo, omitimos esta pregunta."
    assert state["exam"] is None
    assert state["exam_result"] is None
    assert state["struggle"] == 0
    assert h.mapper.calls == []


def test_two_wrong_answers_then_confusion_recommends(make) -> None:
    h = make(
        router=FakeRouter(
            decision("exam", "attention mechanism"),
            decision("exam", "attention mechanism"),
            decision("tutor", "", confusion=True),
        )
    )
    h.say("quiz me")
    h.say("a")
    h.say("quiz me again")
    assert h.say("a")["struggle"] == 2

    state = h.say("I really don't understand")

    assert state["route"] == "recommend"
    assert state["struggle"] == 0
    assert h.tutor.calls == []
    assert state["topic_position"] == 27
    assert (
        "- How transformers work (Unit): https://huggingface.co/learn/llm-course/chapter1/4"
        in state["messages"][-1].content
    )


def test_analyst_failure_does_not_break_the_turn_but_is_logged(make, caplog) -> None:
    h = make(
        router=FakeRouter(decision("tutor", "attention mechanism")),
        extractor=FakeExtractor(error=RuntimeError("boom")),
    )

    with caplog.at_level(logging.WARNING):
        state = h.say("explain attention")

    assert state["messages"][-1].content == "tutor reply"
    assert "boom" in caplog.text
    (event,) = h.store.events()
    assert (
        event["route"],
        event["topic"],
        event["confusion"],
        event["misconception"],
        event["sentiment"],
    ) == (
        "tutor",
        "attention mechanism",
        False,
        None,
        None,
    )


def test_conversations_resume_from_the_sqlite_checkpoint(tmp_path: Path, index, quizzes, store) -> None:
    db = tmp_path / "checkpoints.sqlite"

    def open_graph() -> tuple[Harness, sqlite3.Connection]:
        conn = sqlite3.connect(db, check_same_thread=False)
        router = FakeRouter(decision("tutor", "attention mechanism", confusion=True))
        return Harness(index, quizzes, store, router=router, checkpointer=SqliteSaver(conn)), conn

    first, conn = open_graph()
    assert first.say("first question")["struggle"] == 1
    conn.close()

    second, conn = open_graph()
    state = second.say("second question")
    conn.close()

    assert [m.content for m in state["messages"]][:3] == ["first question", "tutor reply", "second question"]
    assert state["route"] == "recommend"  # the struggle counter survived the restart
    assert state["student_id"] == "ana"


def test_exam_scaffolding_labels_the_gold_explanations_as_english(make) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")))

    asked = h.say("quiero un examen")["messages"][-1].content
    graded = h.say("A")["messages"][-1].content

    assert asked == (
        "Pregunta: What does the attention mechanism do?\n\n"
        "A) Compresses the vocabulary\n"
        "B) Weighs how relevant each token is to the others\n"
        "C) Stores the weights on disk\n\n"
        "Responde con la letra de tu respuesta."
    )
    assert graded == (
        "No del todo.\n\nExplicación del curso (en inglés):\n"
        "A) Attention does not touch the vocabulary.\n\n"
        "Respuesta correcta: B\nB) Right: attention scores token relevance."
    )


def test_correct_feedback_and_multi_answer_instruction(make) -> None:
    h = make(router=FakeRouter(decision("exam", "tokenizers")))

    asked = h.say("examen de tokenizers")["messages"][-1].content
    graded = h.say("A y C")["messages"][-1].content

    assert asked.endswith(
        "Responde con las letras de todas las respuestas correctas (selecciona todas las que apliquen)."
    )
    assert graded == (
        "¡Correcto!\n\nExplicación del curso (en inglés):\n"
        "A) Normalization cleans the text first.\n"
        "C) Splitting into words happens before the model."
    )


def test_clarification_skip_and_empty_states(make, tmp_path, index, store) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")), mapper=FakeMapper([]))
    h.say("examen")

    unclear = h.say("ni idea")["messages"][-1].content
    skipped = h.say("saltar")["messages"][-1].content

    assert unclear == (
        'No pude saber qué opción elegiste. Responde con una letra (A-C) o escribe "saltar" para dejar '
        "esta pregunta."
    )
    assert skipped == "De acuerdo, omitimos esta pregunta."

    empty = Harness(
        index,
        QuizBank([]),
        store,
        router=FakeRouter(decision("exam", "attention"), decision("recommend", "x")),
    )
    assert empty.say("examen")["messages"][-1].content == (
        "Todavía no hay preguntas de examen disponibles; ejecuta `hf-tutor ingest` primero."
    )
    no_material = Harness(
        CourseIndexFactory.empty(tmp_path),
        QuizBank([]),
        AnalyticsStore(tmp_path / "x.sqlite"),
        router=FakeRouter(decision("recommend", "x")),
    )
    assert no_material.say("ayuda")["messages"][-1].content == (
        "No encontré material previo sobre este tema; sigamos con la lección actual."
    )


def test_saltar_also_skips_the_exam(make) -> None:
    h = make(router=FakeRouter(decision("exam", "attention mechanism")))
    h.say("quiz me")

    state = h.say("saltar")

    assert state["messages"][-1].content == "De acuerdo, omitimos esta pregunta."
    assert state["exam"] is None


@pytest.mark.parametrize("failure", ["error", "blank"])
def test_off_topic_uses_the_spanish_fallback_when_the_writer_fails(make, failure: str) -> None:
    writer = FakeWriter(redirect_error=RuntimeError("llm down")) if failure == "error" else FakeWriter("  ")
    h = make(router=FakeRouter(decision("off_topic", "football")), writer=writer)

    state = h.say("who won the match?")

    assert state["messages"][-1].content == (
        "Solo puedo ayudarte con los temas de los cursos de Hugging Face (NLP/LLM y Agents); "
        "¿sobre cuál quieres aprender?"
    )
    assert h.store.events()[-1]["route"] == "off_topic"
    assert h.store.events()[-1]["route"] == "off_topic"


def test_exam_ask_translates_the_question_and_choices_once(make) -> None:
    from tests.fakes import FakeTranslator

    translator = FakeTranslator()
    h = make(router=FakeRouter(decision("exam", "attention mechanism")), translator=translator)

    state = h.say("quiz me on attention")

    assert state["messages"][-1].content == (
        "Pregunta: What does the attention mechanism do? (traducida)\n\n"
        "A) Compresses the vocabulary traducida\n"
        "B) Weighs how relevant each token is to the others traducida\n"
        "C) Stores the weights on disk traducida\n\n"
        "Responde con la letra de tu respuesta."
    )
    exam = state["exam"]
    assert exam["question"] == "What does the attention mechanism do? (traducida)"
    assert [c["text"] for c in exam["choices"]] == [
        "Compresses the vocabulary traducida",
        "Weighs how relevant each token is to the others traducida",
        "Stores the weights on disk traducida",
    ]
    assert exam["correct"] == [1]  # las letras no cambian: se sigue calificando igual
    assert translator.calls == ["What does the attention mechanism do?"]


def test_exam_ask_falls_back_to_english_when_translation_fails(make) -> None:
    from tests.fakes import FailingTranslator

    h = make(router=FakeRouter(decision("exam", "attention mechanism")), translator=FailingTranslator())

    state = h.say("quiz me on attention")

    assert state["messages"][-1].content == QUESTION_1  # la pregunta original, sin traducir
    assert state["exam"]["question"] == "What does the attention mechanism do?"



def test_the_reporter_publishes_when_the_decider_says_yes(make) -> None:
    from tests.fakes import FakeReporter

    reporter = FakeReporter(should=True)
    h = make(
        router=FakeRouter(decision("exam", "attention mechanism")),
        reporter=reporter,
    )

    h.say("quiz me")
    h.say("b")  # termina el examen y el decidor quiere empujar

    assert reporter.published  # hubo al menos una publicación
    published = reporter.published[-1]
    assert "attention" in published.lower()
    assert "## Actividad por estudiante" in published


def test_the_reporter_stays_silent_when_the_decider_drops_it(make) -> None:
    from tests.fakes import FakeReporter

    reporter = FakeReporter(should=False)
    h = make(router=FakeRouter(decision("tutor", "attention")), reporter=reporter)

    state = h.say("what is attention?")

    assert reporter.published == []
    assert state["messages"][-1].content == "tutor reply"  # el turno del estudiante no cambia


def test_a_failing_reporter_never_breaks_the_student_turn(make) -> None:
    from tests.fakes import RaisingReporter

    h = make(router=FakeRouter(decision("tutor", "attention")), reporter=RaisingReporter())

    state = h.say("what is attention?")

    assert state["messages"][-1].content == "tutor reply"
    (event,) = h.store.events()
    assert event["route"] == "tutor"  # el evento del analista se registró igual

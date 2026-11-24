"""The LangGraph workflow: supervisor -> specialist node -> analyst."""

from __future__ import annotations

import logging
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from hf_tutor.agents.analytics import AnalyticsStore
from hf_tutor.agents.i18n import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, text
from hf_tutor.agents.interfaces import Deps, TutorContext
from hf_tutor.agents.quizzes import QuizBank
from hf_tutor.agents.rules import decide_route, format_question, grade_answer, letter, parse_letters
from hf_tutor.corpus.index import CourseIndex

logger = logging.getLogger(__name__)

SPECIALISTS = ("tutor", "exam_ask", "exam_grade", "recommend", "off_topic")
RECENT_MESSAGES = 6
SKIP_WORDS = ("skip", "/skip", "saltar", "/saltar")


class TutorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    student_id: str
    route: str
    topic: str | None
    topic_position: int | None
    struggle: int
    exam: dict[str, Any] | None
    asked_quiz_ids: list[str]
    # Per-turn outputs the analyst reads; the supervisor clears them at the start of every turn.
    exam_result: dict[str, Any] | None
    recommended: list[dict[str, str]]


def build_graph(
    deps: Deps,
    index: CourseIndex,
    quizzes: QuizBank,
    store: AnalyticsStore,
    checkpointer: BaseCheckpointSaver | None = None,
    language: str = DEFAULT_LANGUAGE,
):
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"unsupported language {language!r}; use one of: {', '.join(SUPPORTED_LANGUAGES)}")

    def supervisor(state: TutorState) -> dict[str, Any]:
        reset = {"exam_result": None, "recommended": []}
        exam = state.get("exam")
        awaiting = bool(exam and exam.get("awaiting_answer"))
        struggle = state.get("struggle", 0)
        if awaiting:
            route, struggle = decide_route("tutor", False, struggle, exam_awaiting=True)
            return {**reset, "route": route}

        decision = deps.router.route(state["messages"][-RECENT_MESSAGES:], state.get("topic"))
        topic, position = state.get("topic"), state.get("topic_position")
        if decision.topic.strip() and decision.route != "off_topic":
            topic = decision.topic.strip()
            hits = index.search(topic, k=1)
            position = hits[0].chunk.curriculum_position if hits else None
        route, struggle = decide_route(decision.route, decision.confusion, struggle, exam_awaiting=False)
        return {
            **reset,
            "route": route,
            "topic": topic,
            "topic_position": position,
            "struggle": struggle,
        }

    def tutor(state: TutorState) -> dict[str, Any]:
        context = TutorContext(topic_position=state.get("topic_position"))
        result = deps.tutor.invoke({"messages": state["messages"]}, context=context)
        return {"messages": [AIMessage(content=message_text(result["messages"][-1].content))]}

    def exam_ask(state: TutorState) -> dict[str, Any]:
        asked = state.get("asked_quiz_ids", [])
        quiz = quizzes.pick(state.get("topic_position"), set(asked))
        if quiz is None:
            return {"messages": [AIMessage(content=text(language, "no_questions"))], "exam": None}
        exam = quizzes.to_exam(quiz, state.get("topic") or quiz.unit_title)
        return {
            "messages": [AIMessage(content=format_question(exam, language))],
            "exam": exam,
            "topic": exam["topic"],
            "topic_position": quiz.curriculum_position,
            "asked_quiz_ids": [*asked, quiz.id],
        }

    def exam_grade(state: TutorState) -> dict[str, Any]:
        exam = state["exam"]
        answer = _last_student_text(state)
        if answer.strip().lower() in SKIP_WORDS:
            return {"messages": [AIMessage(content=text(language, "skipped"))], "exam": None}

        n_choices = len(exam["choices"])
        selected = parse_letters(answer, n_choices)
        if selected is None:
            choices = [choice["text"] for choice in exam["choices"]]
            mapped = deps.mapper.map(exam["question"], choices, answer)
            selected = sorted({i for i in mapped if 0 <= i < n_choices})
        if not selected:
            hint = text(language, "unclear", last=letter(n_choices - 1))
            return {"messages": [AIMessage(content=hint)]}

        correct, feedback = grade_answer(exam, selected, language)
        return {
            "messages": [AIMessage(content=feedback)],
            "exam": None,
            "exam_result": {"quiz_id": exam["quiz_id"], "correct": correct},
            "struggle": 0 if correct else state.get("struggle", 0) + 1,
        }

    def recommend(state: TutorState) -> dict[str, Any]:
        topic = state.get("topic") or _last_student_text(state)
        hits = index.search_lessons(topic, k=3, before_position=state.get("topic_position"))
        if not hits:
            return {"messages": [AIMessage(content=text(language, "no_material"))], "struggle": 0}
        lessons = [
            {"title": h.chunk.section_title, "unit": h.chunk.unit_title, "url": h.chunk.url} for h in hits
        ]
        intro = deps.writer.recommendation_intro(state["messages"][-RECENT_MESSAGES:], topic)
        lines = [f"- {lesson['title']} ({lesson['unit']}): {lesson['url']}" for lesson in lessons]
        return {
            "messages": [AIMessage(content=f"{intro}\n\n" + "\n".join(lines))],
            "recommended": lessons,
            "struggle": 0,
        }

    def off_topic(state: TutorState) -> dict[str, Any]:
        try:
            reply = deps.writer.redirect(state["messages"][-RECENT_MESSAGES:])
        except Exception as exc:  # a failing LLM must not leave the student without an answer
            logger.warning("off-topic redirect failed: %s", exc)
            reply = ""
        return {"messages": [AIMessage(content=reply.strip() or text(language, "off_topic_fallback"))]}

    def analyst(state: TutorState, config: RunnableConfig) -> dict[str, Any]:
        record = None
        try:
            record = deps.analyst.extract(state["messages"][-RECENT_MESSAGES:])
        except Exception as exc:  # analytics must never break the student's turn
            logger.warning("analyst extraction failed: %s", exc)

        result = state.get("exam_result")
        exam = state.get("exam")
        quiz_id, correct = None, None
        if result:
            quiz_id, correct = result["quiz_id"], result["correct"]
        elif state["route"] == "exam_ask" and exam:
            quiz_id = exam["quiz_id"]
        topic = state.get("topic") if result else (record.topic if record else "") or state.get("topic")

        store.record(
            student_id=state.get("student_id") or "anonymous",
            thread_id=config["configurable"]["thread_id"],
            route=state["route"],
            topic=topic,
            confusion=bool(record and record.confusion),
            misconception=record.misconception if record else None,
            sentiment=record.sentiment if record else None,
            exam_quiz_id=quiz_id,
            exam_correct=correct,
            recommended=state.get("recommended") or [],
        )
        return {}

    builder = StateGraph(TutorState)
    builder.add_node("supervisor", supervisor)
    for name, node in zip(SPECIALISTS, (tutor, exam_ask, exam_grade, recommend, off_topic), strict=True):
        builder.add_node(name, node)
        builder.add_edge(name, "analyst")
    builder.add_node("analyst", analyst)
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", lambda state: state["route"], list(SPECIALISTS))
    builder.add_edge("analyst", END)
    return builder.compile(checkpointer=checkpointer)


def _last_student_text(state: TutorState) -> str:
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message_text(message.content)
    return ""


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part if isinstance(part, str) else part.get("text", "") for part in content)

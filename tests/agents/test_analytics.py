from itertools import count
from pathlib import Path

from hf_tutor.agents.analytics import AnalyticsStore


def make_store(path: Path) -> AnalyticsStore:
    ticks = count(1)
    return AnalyticsStore(path, clock=lambda: f"2026-11-24T10:00:{next(ticks):02d}+00:00")


def test_record_stores_every_field_and_events_returns_them_in_order(tmp_path: Path) -> None:
    store = make_store(tmp_path / "a.sqlite")
    store.record(
        student_id="ana",
        thread_id="t1",
        route="recommend",
        topic="Tokenizers",
        confusion=True,
        misconception="thinks tokens are words",
        sentiment="negative",
        recommended=[{"title": "Tokenizers", "url": "https://x/1"}],
    )
    store.record(student_id="ana", thread_id="t1", route="tutor", topic="attention")

    first, second = store.events("ana")

    assert first == {
        "id": 1,
        "ts": "2026-11-24T10:00:01+00:00",
        "student_id": "ana",
        "thread_id": "t1",
        "route": "recommend",
        "topic": "Tokenizers",
        "confusion": True,
        "misconception": "thinks tokens are words",
        "sentiment": "negative",
        "exam_quiz_id": None,
        "exam_correct": None,
        "recommended": [{"title": "Tokenizers", "url": "https://x/1"}],
    }
    assert second["route"] == "tutor"
    assert second["confusion"] is False
    assert second["misconception"] is None
    assert second["recommended"] == []


def test_events_filters_by_student_and_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "a.sqlite"
    store = make_store(path)
    store.record(student_id="ana", thread_id="t1", route="tutor", topic="x")
    store.record(student_id="luis", thread_id="t2", route="tutor", topic="y")

    reopened = AnalyticsStore(path)

    assert [e["student_id"] for e in reopened.events()] == ["ana", "luis"]
    assert [e["topic"] for e in reopened.events("luis")] == ["y"]
    assert reopened.events("nobody") == []


def test_events_per_student_counts_and_orders_by_activity(tmp_path: Path) -> None:
    store = make_store(tmp_path / "a.sqlite")
    for student in ["ana", "luis", "luis", "luis", "ana"]:
        store.record(student_id=student, thread_id="t", route="tutor", topic="x")
    store.record(student_id="zoe", thread_id="t", route="tutor", topic="x")

    assert store.events_per_student() == [
        {"student_id": "luis", "events": 3, "last_seen": "2026-11-24T10:00:04+00:00"},
        {"student_id": "ana", "events": 2, "last_seen": "2026-11-24T10:00:05+00:00"},
        {"student_id": "zoe", "events": 1, "last_seen": "2026-11-24T10:00:06+00:00"},
    ]


def test_confusion_by_topic_groups_case_insensitively_and_skips_clear_turns(tmp_path: Path) -> None:
    store = make_store(tmp_path / "a.sqlite")
    for topic, confusion in [
        ("Tokenizers", True),
        (" tokenizers ", True),
        ("attention", True),
        ("attention", False),
        ("", True),
        ("lonely", False),
    ]:
        store.record(student_id="ana", thread_id="t", route="tutor", topic=topic, confusion=confusion)

    assert store.confusion_by_topic() == [
        {"topic": "tokenizers", "confusions": 2},
        {"topic": "attention", "confusions": 1},
    ]
    assert store.confusion_by_topic(limit=1) == [{"topic": "tokenizers", "confusions": 2}]


def test_exam_accuracy_by_topic_counts_only_graded_answers(tmp_path: Path) -> None:
    store = make_store(tmp_path / "a.sqlite")
    for topic, quiz, correct in [
        ("Tokenizers", "q2", True),
        ("tokenizers", "q2", False),
        ("tokenizers", "q2", False),
        ("attention", "q1", True),
    ]:
        store.record(
            student_id="ana",
            thread_id="t",
            route="exam_grade",
            topic=topic,
            exam_quiz_id=quiz,
            exam_correct=correct,
        )
    store.record(student_id="ana", thread_id="t", route="exam_ask", topic="attention", exam_quiz_id="q1")

    assert store.exam_accuracy_by_topic() == [
        {"topic": "attention", "attempts": 1, "correct": 1, "accuracy": 1.0},
        {"topic": "tokenizers", "attempts": 3, "correct": 1, "accuracy": 1 / 3},
    ]


def test_recommendations_flattens_given_lessons_newest_last(tmp_path: Path) -> None:
    store = make_store(tmp_path / "a.sqlite")
    store.record(
        student_id="ana",
        thread_id="t",
        route="recommend",
        topic="tools",
        recommended=[{"title": "A", "url": "u1"}, {"title": "B", "url": "u2"}],
    )
    store.record(student_id="luis", thread_id="t", route="tutor", topic="tools")
    store.record(
        student_id="luis",
        thread_id="t",
        route="recommend",
        topic="rag",
        recommended=[{"title": "C", "url": "u3"}],
    )

    assert store.recommendations() == [
        {"ts": "2026-11-24T10:00:01+00:00", "student_id": "ana", "topic": "tools", "title": "A", "url": "u1"},
        {"ts": "2026-11-24T10:00:01+00:00", "student_id": "ana", "topic": "tools", "title": "B", "url": "u2"},
        {"ts": "2026-11-24T10:00:03+00:00", "student_id": "luis", "topic": "rag", "title": "C", "url": "u3"},
    ]
    assert [r["title"] for r in store.recommendations("luis")] == ["C"]


def seeded_store(tmp_path: Path) -> AnalyticsStore:
    store = make_store(tmp_path / "s.sqlite")
    store.record(student_id="ana", thread_id="t", route="tutor", topic="Attention", confusion=True)
    store.record(
        student_id="ben",
        thread_id="t",
        route="tutor",
        topic="attention",
        confusion=True,
        misconception="attention is a database lookup",
    )
    store.record(
        student_id="ana",
        thread_id="t",
        route="exam_grade",
        topic="attention",
        exam_quiz_id="q",
        exam_correct=False,
    )
    store.record(
        student_id="ben",
        thread_id="t",
        route="exam_grade",
        topic="attention",
        exam_quiz_id="q",
        exam_correct=True,
    )
    store.record(
        student_id="ana", thread_id="t", route="tutor", topic="tools", misconception="tools run themselves"
    )
    store.record(student_id="ana", thread_id="t", route="tutor", topic="tools", misconception="  ")
    return store


def test_confusion_by_topic_can_be_filtered_by_student(tmp_path: Path) -> None:
    store = seeded_store(tmp_path)

    assert store.confusion_by_topic() == [{"topic": "attention", "confusions": 2}]
    assert store.confusion_by_topic(student_id="ben") == [{"topic": "attention", "confusions": 1}]
    assert store.confusion_by_topic(student_id="nobody") == []


def test_exam_accuracy_by_topic_can_be_filtered_by_student(tmp_path: Path) -> None:
    store = seeded_store(tmp_path)

    assert store.exam_accuracy_by_topic() == [
        {"topic": "attention", "attempts": 2, "correct": 1, "accuracy": 0.5}
    ]
    assert store.exam_accuracy_by_topic(student_id="ana") == [
        {"topic": "attention", "attempts": 1, "correct": 0, "accuracy": 0.0}
    ]


def test_recent_misconceptions_are_newest_first_and_skip_blank_ones(tmp_path: Path) -> None:
    store = seeded_store(tmp_path)

    assert store.recent_misconceptions() == [
        {
            "ts": "2026-11-24T10:00:05+00:00",
            "student_id": "ana",
            "topic": "tools",
            "misconception": "tools run themselves",
        },
        {
            "ts": "2026-11-24T10:00:02+00:00",
            "student_id": "ben",
            "topic": "attention",
            "misconception": "attention is a database lookup",
        },
    ]
    assert [m["student_id"] for m in store.recent_misconceptions(student_id="ben")] == ["ben"]
    assert len(store.recent_misconceptions(limit=1)) == 1


def test_report_markdown_aggregates_the_four_sections(tmp_path: Path) -> None:
    from hf_tutor.agents.analytics import AnalyticsStore

    store = AnalyticsStore(tmp_path / "analytics.sqlite", clock=lambda: "2026-11-27T00:00:00+00:00")
    store.record(student_id="ana", thread_id="t", route="tutor", topic="attention", confusion=True,
                 misconception="thinks attention stores weights", sentiment="negative")
    store.record(student_id="ben", thread_id="t", route="recommend", topic="attention",
                 recommended=[{"title": "A", "unit": "U", "url": "u://a"}])

    report = store.report_markdown()

    assert report.startswith("# Reporte del docente")
    assert "ana" in report and "ben" in report
    assert "attention" in report and "A" in report
    assert "thinks attention stores weights" in report

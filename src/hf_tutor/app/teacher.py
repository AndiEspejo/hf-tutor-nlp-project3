"""Teacher page: insights aggregated from the analytics store."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import streamlit as st

from hf_tutor.agents.i18n import text
from hf_tutor.app.runtime import get_store, settings_or_stop


def render_teacher() -> None:
    t = partial(text, settings_or_stop().language)
    store = get_store()
    st.title(t("teacher_title"))

    students = sorted(row["student_id"] for row in store.events_per_student())
    if not students:
        st.info(t("teacher_empty"))
        return

    choice = st.selectbox(t("student_filter"), [t("filter_all"), *students])
    student = None if choice == t("filter_all") else choice

    activity = [r for r in store.events_per_student() if student in (None, r["student_id"])]
    events, shown = st.columns(2)
    events.metric(t("metric_events"), sum(r["events"] for r in activity))
    shown.metric(t("metric_students"), len(activity))

    _section(
        t,
        "section_activity",
        "teacher_empty",
        [
            {
                t("col_student"): r["student_id"],
                t("col_events"): r["events"],
                t("col_last_seen"): r["last_seen"],
            }
            for r in activity
        ],
    )
    confusion = [
        {t("col_topic"): r["topic"], t("col_confusions"): r["confusions"]}
        for r in store.confusion_by_topic(student_id=student)
    ]
    _section(t, "section_confusion", "no_confusion", confusion, chart=(t("col_topic"), t("col_confusions")))
    exams = [
        {
            t("col_topic"): r["topic"],
            t("col_attempts"): r["attempts"],
            t("col_correct"): r["correct"],
            t("col_accuracy"): r["accuracy"],
        }
        for r in store.exam_accuracy_by_topic(student_id=student)
    ]
    _section(t, "section_exams", "no_exams", exams, chart=(t("col_topic"), t("col_accuracy")))
    recommendations = [
        {
            t("col_date"): r["ts"],
            t("col_student"): r["student_id"],
            t("col_topic"): r["topic"],
            t("col_lesson"): r["title"],
            t("col_url"): r["url"],
        }
        for r in store.recommendations(student)
    ]
    _section(t, "section_recommendations", "no_recommendations", recommendations)
    misconceptions = [
        {
            t("col_date"): r["ts"],
            t("col_student"): r["student_id"],
            t("col_topic"): r["topic"],
            t("col_misconception"): r["misconception"],
        }
        for r in store.recent_misconceptions(student_id=student)
    ]
    _section(t, "section_misconceptions", "no_misconceptions", misconceptions)


def _section(
    t: Callable[..., str],
    title: str,
    empty: str,
    rows: list[dict[str, Any]],
    chart: tuple[str, str] | None = None,
) -> None:
    st.subheader(t(title))
    if not rows:
        st.caption(t(empty))
        return
    st.dataframe(rows, hide_index=True)
    if chart:
        x, y = chart
        st.bar_chart(rows, x=x, y=y)

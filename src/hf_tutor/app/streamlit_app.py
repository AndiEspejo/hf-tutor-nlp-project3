"""Streamlit entry point: `hf-tutor app` runs this script with `streamlit run`."""

from __future__ import annotations

import streamlit as st

from hf_tutor.agents.i18n import text
from hf_tutor.app.runtime import settings_or_stop
from hf_tutor.app.student import render_student
from hf_tutor.app.teacher import render_teacher


def build_pages(language: str) -> list[st.Page]:
    return [
        st.Page(render_student, title=text(language, "page_student"), url_path="estudiante", default=True),
        st.Page(render_teacher, title=text(language, "page_teacher"), url_path="docente"),
    ]


def main() -> None:
    st.set_page_config(page_title="hf-tutor", page_icon="🎓", layout="wide")
    st.navigation(build_pages(settings_or_stop().language)).run()


if __name__ == "__main__":
    main()

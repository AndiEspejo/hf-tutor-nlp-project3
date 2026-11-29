"""Punto de entrada de Streamlit: `hf-tutor app` ejecuta este script con `streamlit run`."""

from __future__ import annotations

import streamlit as st

from hf_tutor.app.student import render_student


def build_pages() -> list[st.Page]:
    return [st.Page(render_student, title="Estudiante", url_path="estudiante", default=True)]


def main() -> None:
    st.set_page_config(page_title="hf-tutor", page_icon="🎓", layout="wide")
    st.navigation(build_pages()).run()


if __name__ == "__main__":
    main()

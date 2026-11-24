"""Shared app resources: settings, the compiled tutor graph, and the analytics store."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from hf_tutor.agents.analytics import AnalyticsStore
from hf_tutor.agents.chat import IndexNotBuiltError, build_chat_graph
from hf_tutor.config import ConfigError, Settings, load_settings


@dataclass(frozen=True)
class Runtime:
    graph: object
    settings: Settings


def create_runtime() -> Runtime:
    """Build the graph from the environment; raises ConfigError or IndexNotBuiltError."""
    from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder

    settings = load_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    graph, _store, _close = build_chat_graph(settings, embedder)
    return Runtime(graph=graph, settings=settings)


@st.cache_resource(show_spinner=False)
def get_settings() -> Settings:
    return load_settings(require_api_key=False)


@st.cache_resource(show_spinner=False)
def get_runtime() -> Runtime:
    return create_runtime()


@st.cache_resource(show_spinner=False)
def get_store() -> AnalyticsStore:
    return AnalyticsStore(get_settings().analytics_db)


def settings_or_stop() -> Settings:
    """The settings, or an `st.error` with the exact message and a stopped script."""
    try:
        return get_settings()
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()


def runtime_or_stop() -> Runtime:
    """The tutor graph, or an `st.error` with the exact message and a stopped script."""
    try:
        return get_runtime()
    except (ConfigError, IndexNotBuiltError) as exc:
        st.error(str(exc))
        st.stop()

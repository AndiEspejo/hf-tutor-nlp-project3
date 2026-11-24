import json
from pathlib import Path

import pytest
import streamlit as st

from hf_tutor.agents.analytics import AnalyticsStore
from hf_tutor.agents.interfaces import Deps
from hf_tutor.corpus.index import CourseIndex
from tests.agents.conftest import CHUNKS, QUIZZES
from tests.fakes import FakeExtractor, FakeMapper, FakeRouter, FakeTutor, FakeWriter, HashingEmbedder


class AppEnv:
    """An isolated data dir plus fake deps wired in place of the OpenRouter-backed ones."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.deps = Deps(
            router=FakeRouter(),
            tutor=FakeTutor(),
            mapper=FakeMapper(),
            writer=FakeWriter(),
            analyst=FakeExtractor(),
        )
        self.deps_built = 0

    def build_index(self) -> None:
        CourseIndex(self.data_dir / "chroma", HashingEmbedder()).rebuild(CHUNKS)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(q.to_record()) for q in QUIZZES]
        (self.data_dir / "quizzes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    @property
    def store(self) -> AnalyticsStore:
        return AnalyticsStore(self.data_dir / "analytics.sqlite")


@pytest.fixture()
def app_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env = AppEnv(tmp_path / "data")
    monkeypatch.chdir(tmp_path)  # the working directory has no dotenv file to pick up
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_DATA_DIR", str(env.data_dir))
    monkeypatch.setenv("HF_TUTOR_LANGUAGE", "es")
    monkeypatch.setattr(
        "hf_tutor.corpus.embeddings.SentenceTransformerEmbedder", lambda *a, **k: HashingEmbedder()
    )

    def fake_build_deps(settings, index):
        env.deps_built += 1
        return env.deps

    monkeypatch.setattr("hf_tutor.agents.chat.build_deps", fake_build_deps)
    st.cache_resource.clear()
    yield env
    st.cache_resource.clear()

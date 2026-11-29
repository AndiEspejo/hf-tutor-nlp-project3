import pytest

from hf_tutor.agents.chat import build_chat_graph, chat_turn
from hf_tutor.config import load_settings
from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder


@pytest.mark.live
def test_one_real_turn_through_the_configured_provider(tmp_path) -> None:
    settings = load_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)

    graph, store, close = build_chat_graph(settings, embedder, db_dir=tmp_path)
    try:
        reply = chat_turn(graph, "live-student", "live-thread", "What is a tokenizer?")
    finally:
        close()

    assert reply.strip()
    assert [e["route"] for e in store.events("live-student")] == ["tutor"]

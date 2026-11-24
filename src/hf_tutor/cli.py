"""Command-line entry point."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from hf_tutor.config import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hf-tutor",
        description="Multi-agent RAG tutor over the Hugging Face Agents and NLP/LLM courses.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    commands.add_parser(
        "ingest",
        help="fetch both courses, extract quizzes, and build the vector index",
        description="Fetch the Hugging Face LLM and Agents courses into HF_TUTOR_DATA_DIR/raw, write "
        "lessons.json and quizzes.jsonl, and rebuild the local vector index. Needs no API key.",
    )
    chat = commands.add_parser(
        "chat",
        help="chat with the tutor (Socratic mode, exam simulation, recommendations)",
        description="Interactive chat with the multi-agent tutor. Needs OPENROUTER_API_KEY and a built index "
        "(run `hf-tutor ingest` first). Type /exit to quit.",
    )
    chat.add_argument("--student", default="student", help="student id used for the teacher analytics")
    chat.add_argument("--thread", default=None, help="conversation id; reuse it to resume a conversation")
    app = commands.add_parser(
        "app",
        help="open the Streamlit app (student chat and teacher panel)",
        description="Run the Streamlit app with a student chat page and a teacher panel. The student page "
        "needs OPENROUTER_API_KEY and a built index (run `hf-tutor ingest` first); the teacher panel only "
        "reads the analytics database. Set HF_TUTOR_LANGUAGE to es (default) or en.",
    )
    app.add_argument("--port", type=int, default=None, help="port for the Streamlit server (default: 8501)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        _ingest()
    elif args.command == "chat":
        _chat(args.student, args.thread or uuid.uuid4().hex[:8])
    elif args.command == "app":
        _app(args.port)
    else:
        parser.print_help()


def _ingest() -> None:
    from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder
    from hf_tutor.corpus.pipeline import run_ingest

    settings = load_settings(require_api_key=False)
    embedder = SentenceTransformerEmbedder(settings.embedding_model, show_progress=True)
    report = run_ingest(settings, embedder)
    print(
        f"Indexed {report.chunks} chunks from {report.lessons} lessons; "
        f"extracted {report.quizzes} quiz questions into {settings.data_dir}."
    )
    if report.missing:
        print(f"Missing source files ({len(report.missing)}): {', '.join(report.missing)}")


def _chat(student: str, thread: str) -> None:
    from hf_tutor.agents.chat import IndexNotBuiltError
    from hf_tutor.config import ConfigError

    try:
        _start_chat(load_settings(), student, thread)
    except (ConfigError, IndexNotBuiltError) as exc:
        raise SystemExit(f"hf-tutor: {exc}") from exc


def _start_chat(settings, student: str, thread: str) -> None:
    from hf_tutor.agents.chat import build_chat_graph, run_chat
    from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    graph, _store, close = build_chat_graph(settings, embedder)
    try:
        run_chat(graph, student, thread)
    finally:
        close()


def _app(port: int | None) -> None:
    entry = Path(__file__).parent / "app" / "streamlit_app.py"
    # Headless skips Streamlit's first-run email prompt, which otherwise blocks startup;
    # the server still prints the local URL to open.
    argv = ["run", str(entry), "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    if port is not None:
        argv += ["--server.port", str(port)]
    _run_streamlit(argv)


def _run_streamlit(argv: list[str]) -> None:
    from streamlit.web.cli import main as streamlit_main

    streamlit_main.main(args=argv, prog_name="hf-tutor app")

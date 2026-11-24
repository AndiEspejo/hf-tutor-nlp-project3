"""Command-line entry point."""

from __future__ import annotations

import argparse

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
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        _ingest()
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

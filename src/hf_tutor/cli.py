"""Punto de entrada de línea de comandos."""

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
        description="Interactive chat with the multi-agent tutor. Needs the API key of the configured "
        "provider (OPENROUTER_API_KEY by default; ANTHROPIC_API_KEY with HF_TUTOR_PROVIDER=anthropic) and a "
        "built index (run `hf-tutor ingest` first). Type /exit to quit.",
    )
    chat.add_argument("--student", default="student", help="student id used for the teacher analytics")
    chat.add_argument("--thread", default=None, help="conversation id; reuse it to resume a conversation")
    app = commands.add_parser(
        "app",
        help="open the Streamlit app (student chat and teacher panel)",
        description="Run the Streamlit app with a student chat page and a teacher panel. The student page "
        "needs the API key of the configured provider (OPENROUTER_API_KEY by default, or "
        "ANTHROPIC_API_KEY with HF_TUTOR_PROVIDER=anthropic) and a built index (run `hf-tutor ingest` "
        "first); the teacher panel only reads the analytics database.",
    )
    app.add_argument("--port", type=int, default=None, help="port for the Streamlit server (default: 8501)")
    evaluate = commands.add_parser(
        "eval",
        help="run the offline evaluations",
        description="Offline evaluations of the tutor. Results are written under evals/results/.",
    )
    evals = evaluate.add_subparsers(dest="eval_command", metavar="EVAL", required=True)
    retrieval = evals.add_parser(
        "retrieval",
        help="retrieval quality: quiz questions as queries, hit@k / MRR@k / precision@k",
        description="Use every question of data/quizzes.jsonl (stem only) as a query and check whether the "
        "top-k chunks come from the quiz's course and unit. Needs no API key and a built index "
        "(run `hf-tutor ingest` first). Writes retrieval-<model>.json and retrieval-<model>-errors.csv "
        "under evals/results/.",
    )
    retrieval.add_argument("--k", type=int, default=5, help="extra cutoff to report next to 1, 3, and 5")
    retrieval.add_argument(
        "--embedding-model",
        default=None,
        help="compare another embedding model: builds a separate index under "
        "HF_TUTOR_DATA_DIR/eval_indexes/ from the raw course data (default: the configured model and index)",
    )

    for name, help_text in (
        ("router", "supervisor routing accuracy over the gold chat messages"),
        ("mapper", "exam free-text answer mapping accuracy over the gold cases"),
        ("socratic", "socratic quality via an LLM judge + citation faithfulness (needs the judge key)"),
        ("stuck", "stuck-detection recall replaying the gold transcripts through the real graph"),
    ):
        sub = evals.add_parser(name, help=help_text, description=help_text)
        sub.add_argument(
            "--limit",
            type=int,
            default=None,
            help="run only the first N gold cases (cost control; default: all)",
        )
        if name == "socratic":
            sub.add_argument(
                "--judge-model",
                default=None,
                help="override the judge model (default: an open model on OpenRouter; never the chat model)",
            )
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
    elif args.command == "eval":
        if args.eval_command == "retrieval":
            _eval_retrieval(args.k, args.embedding_model)
        else:
            _eval_llm(args.eval_command, args.limit, getattr(args, "judge_model", None))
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


def _eval_retrieval(k: int, model: str | None) -> None:
    from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder
    from hf_tutor.evals import retrieval

    if k < 1:
        raise SystemExit("hf-tutor: --k must be at least 1")
    settings = load_settings(require_api_key=False)
    try:
        report = retrieval.run_retrieval_eval(
            settings,
            lambda name: SentenceTransformerEmbedder(name, show_progress=True),
            model=model,
            k=k,
            results_dir=Path("evals/results"),
        )
    except retrieval.EvalError as exc:
        raise SystemExit(f"hf-tutor: {exc}") from exc
    print(retrieval.format_report(report))
    print(f"\nWrote {report.json_path} and {report.errors_path}")


def _eval_llm(name: str, limit: int | None, judge_model: str | None) -> None:
    """Evals con LLM real: router/mapper corren contra el chat model; socratic/stuck usan el grafo."""
    from hf_tutor.config import ConfigError
    from hf_tutor.evals import llm as llm_evals
    from hf_tutor.evals.llm import DATASET_DIR
    from hf_tutor.evals.llm_datasets import (
        load_mapper_cases,
        load_router_cases,
        load_socratic_cases,
        load_stuck_cases,
    )
    from hf_tutor.evals.llm_datasets import (
        truncate as truncate_cases,
    )

    settings = load_settings()
    try:
        if name == "router":
            cases = truncate_cases(load_router_cases(DATASET_DIR), limit)
            report = _eval_router(settings, cases)
        elif name == "mapper":
            cases = truncate_cases(load_mapper_cases(DATASET_DIR), limit)
            report = _eval_mapper(settings, cases)
        elif name == "socratic":
            cases = truncate_cases(load_socratic_cases(DATASET_DIR), limit)
            report = _eval_socratic(settings, cases, judge_model)
        elif name == "stuck":
            cases = truncate_cases(load_stuck_cases(DATASET_DIR), limit)
            report = _eval_stuck(settings, cases)
        else:  # pragma: no cover - argparse restringe los valores
            raise SystemExit(f"hf-tutor: unknown eval {name!r}")
    except ConfigError as exc:
        raise SystemExit(f"hf-tutor: {exc}") from exc
    print(llm_evals.format_report(name, report))


def _eval_router(settings, cases):
    from hf_tutor.agents.llm import LLMRouter, make_llm, structured_method
    from hf_tutor.evals import llm as llm_evals

    router = LLMRouter(make_llm(settings), method=structured_method(settings))
    return llm_evals.run_router_eval(cases, router)


def _eval_mapper(settings, cases):
    from hf_tutor.agents.llm import LLMAnswerMapper, make_llm, structured_method
    from hf_tutor.evals import llm as llm_evals

    mapper = LLMAnswerMapper(make_llm(settings), method=structured_method(settings))
    return llm_evals.run_mapper_eval(cases, mapper)


def _eval_socratic(settings, cases, judge_model):
    from hf_tutor.agents.chat import build_chat_graph
    from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder
    from hf_tutor.evals import llm as llm_evals
    from hf_tutor.evals.llm_judge import GraphSocraticApp, LLMTutorJudge, build_judge_llm

    graph, _store, close = build_chat_graph(settings, SentenceTransformerEmbedder(settings.embedding_model))
    try:
        judge = LLMTutorJudge(build_judge_llm(settings, judge_model), method="json_schema")
        return llm_evals.run_socratic_eval(
            cases,
            GraphSocraticApp(graph),
            judge,
            lesson_urls=llm_evals.valid_lesson_urls(settings.data_dir / "lessons.json"),
        )
    finally:
        close()


def _eval_stuck(settings, cases):
    from hf_tutor.agents.chat import build_chat_graph
    from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder
    from hf_tutor.evals import llm as llm_evals
    from hf_tutor.evals.llm_judge import GraphStuckReplayer

    graph, _store, close = build_chat_graph(settings, SentenceTransformerEmbedder(settings.embedding_model))
    try:
        return llm_evals.run_stuck_eval(cases, GraphStuckReplayer(graph))
    finally:
        close()


def _app(port: int | None) -> None:
    entry = Path(__file__).parent / "app" / "streamlit_app.py"
    # Headless evita el prompt de email de primera ejecución de Streamlit, que si no bloquea el arranque;
    # el servidor igual imprime la URL local para abrir.
    argv = ["run", str(entry), "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    if port is not None:
        argv += ["--server.port", str(port)]
    _run_streamlit(argv)


def _run_streamlit(argv: list[str]) -> None:
    from streamlit.web.cli import main as streamlit_main

    streamlit_main.main(args=argv, prog_name="hf-tutor app")

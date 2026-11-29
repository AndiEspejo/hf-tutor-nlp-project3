from pathlib import Path

import pytest

from hf_tutor.cli import main
from tests.fakes import HashingEmbedder


def test_help_lists_the_chat_command(capsys: pytest.CaptureFixture[str]) -> None:
    main([])

    out = capsys.readouterr().out
    assert "chat" in out and "ingest" in out and "app" in out


def test_chat_help_documents_student_and_thread(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["chat", "--help"])

    out = capsys.readouterr().out
    assert exit_info.value.code == 0
    assert "--student" in out and "--thread" in out and "OPENROUTER_API_KEY" in out


def test_chat_without_an_api_key_fails_with_the_config_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # no dotenv file here
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        main(["chat"])

    message = exit_info.value.code
    assert message.startswith("hf-tutor: OPENROUTER_API_KEY is not set")
    assert capsys.readouterr().out == ""


def test_chat_with_an_empty_index_asks_to_run_ingest(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        "hf_tutor.corpus.embeddings.SentenceTransformerEmbedder", lambda *a, **k: HashingEmbedder()
    )

    with pytest.raises(SystemExit) as exit_info:
        main(["chat"])

    assert exit_info.value.code == "hf-tutor: the course index is empty; run `hf-tutor ingest` first"


def test_chat_runs_the_loop_with_the_student_and_thread_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    calls: dict = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        "hf_tutor.cli._start_chat",
        lambda settings, student, thread: calls.update(
            student=student, thread=thread, data_dir=settings.data_dir
        ),
    )

    main(["chat", "--student", "ana", "--thread", "t7"])

    assert calls == {"student": "ana", "thread": "t7", "data_dir": tmp_path / "data"}


def test_chat_defaults_to_a_generated_thread_id(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    calls: dict = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(
        "hf_tutor.cli._start_chat",
        lambda settings, student, thread: calls.update(student=student, thread=thread),
    )

    main(["chat"])

    assert calls["student"] == "student"
    assert len(calls["thread"]) == 8


def test_app_help_documents_the_port_and_the_requirements(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["app", "--help"])

    out = capsys.readouterr().out
    assert exit_info.value.code == 0
    assert "--port" in out and "OPENROUTER_API_KEY" in out and "Streamlit" in out
    assert "HF_TUTOR_LANGUAGE" not in out


def test_app_launches_streamlit_on_the_entry_script_with_the_port(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict = {}
    monkeypatch.setattr("hf_tutor.cli._run_streamlit", lambda argv: calls.update(argv=argv))

    main(["app", "--port", "8600"])

    argv = calls["argv"]
    assert argv[0] == "run" and argv[1].endswith("hf_tutor/app/streamlit_app.py")
    assert argv[2:] == [*HEADLESS_FLAGS, "--server.port", "8600"]


def test_app_without_a_port_lets_streamlit_pick_its_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict = {}
    monkeypatch.setattr("hf_tutor.cli._run_streamlit", lambda argv: calls.update(argv=argv))

    main(["app"])

    assert calls["argv"][2:] == HEADLESS_FLAGS


# Headless evita el prompt de email de primera ejecución de Streamlit, que si no bloquea el arranque.
HEADLESS_FLAGS = ["--server.headless", "true", "--browser.gatherUsageStats", "false"]


def test_help_lists_the_eval_command(capsys: pytest.CaptureFixture[str]) -> None:
    main([])

    assert "eval" in capsys.readouterr().out


def test_eval_retrieval_help_documents_the_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["eval", "retrieval", "--help"])

    out = capsys.readouterr().out
    assert exit_info.value.code == 0
    assert "--k" in out and "--embedding-model" in out and "evals/results" in out


def test_eval_retrieval_without_quizzes_fails_with_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TUTOR_DATA_DIR", str(tmp_path / "data"))

    with pytest.raises(SystemExit) as exit_info:
        main(["eval", "retrieval"])

    message = exit_info.value.code
    assert message.startswith("hf-tutor: ") and "quizzes.jsonl not found" in message
    assert "hf-tutor ingest" in message
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "evals").exists()


def test_eval_retrieval_prints_the_tables_and_the_output_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    from hf_tutor.evals.retrieval import RetrievalEvalReport

    calls: dict = {}
    summary = {"queries": 2, "at_k": {1: {"hit": 0.5, "mrr": 0.5, "precision": 0.25, "zero_hit_queries": 1}}}
    report = RetrievalEvalReport(
        model="m/x",
        k=1,
        ks=[1],
        dataset_size=2,
        timestamp="t",
        metrics={"overall": summary, "per_course": {"llm-course": summary}},
        json_path=tmp_path / "r.json",
        errors_path=tmp_path / "r-errors.csv",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "hf_tutor.evals.retrieval.run_retrieval_eval",
        lambda settings, factory, model, k, results_dir: (
            calls.update(model=model, k=k, dir=results_dir) or report
        ),
    )

    main(["eval", "retrieval", "--k", "1", "--embedding-model", "m/x"])

    out = capsys.readouterr().out
    assert calls == {"model": "m/x", "k": 1, "dir": Path("evals/results")}
    assert "llm-course" in out and "0.500" in out and "r.json" in out and "r-errors.csv" in out


def test_eval_retrieval_rejects_a_non_positive_k(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        main(["eval", "retrieval", "--k", "0"])

    assert exit_info.value.code == "hf-tutor: --k must be at least 1"

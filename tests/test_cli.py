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


# Headless skips Streamlit's first-run email prompt, which otherwise blocks startup.
HEADLESS_FLAGS = ["--server.headless", "true", "--browser.gatherUsageStats", "false"]

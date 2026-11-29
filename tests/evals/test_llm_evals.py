"""Tests offline de los evals LLM: métricas puras y runners con fakes."""

from pathlib import Path

import pytest

from hf_tutor.evals import llm
from hf_tutor.evals.llm_datasets import (
    DatasetError,
    MapperCase,
    RouterCase,
    SocraticCase,
    load_router_cases,
)
from hf_tutor.evals.llm_metrics import (
    MapperOutcome,
    RouteOutcome,
    SocraticOutcome,
    StuckOutcome,
    mapper_summary,
    route_summary,
    socratic_summary,
    stuck_summary,
)


def test_route_summary_scores_accuracy_and_per_route() -> None:
    outcomes = [
        RouteOutcome("a", "m", "tutor", "tutor"),
        RouteOutcome("b", "m", "exam", "tutor"),
        RouteOutcome("c", "m", "tutor", "", error="boom"),
    ]

    summary = route_summary(outcomes)

    assert summary["cases"] == 3 and summary["errors"] == 1
    assert summary["by_expected_route"]["exam"]["accuracy"] == 0.0
    assert summary["by_expected_route"]["tutor"]["accuracy"] == 1.0


def test_mapper_summary_is_strict_on_complete_answer_sets() -> None:
    outcomes = [
        MapperOutcome("a", "q", "b", ["B"], ["B"]),
        MapperOutcome("b", "q", "a y c", ["A", "C"], ["A"]),  # perdió una letra
        MapperOutcome("c", "q", "x", ["A"], ["A", "D"]),  # una de más
    ]

    summary = mapper_summary(outcomes)

    assert summary["accuracy"] == pytest.approx(1 / 3)
    assert summary["letter_recall"] == pytest.approx(3 / 4)
    assert summary["extra_letters"] == 1


def test_socratic_summary_averages_rubric_and_faithfulness() -> None:
    good = SocraticOutcome("a", "reply", 5, True, True, True, True, True)
    bad = SocraticOutcome("b", "reply", 2, True, False, False, True, True)
    errored = SocraticOutcome("c", "", 0, False, False, False, False, False, error="boom")

    summary = socratic_summary([good, bad, errored])

    assert summary["cases"] == 3 and summary["errors"] == 1
    assert summary["mean_score"] == pytest.approx(3.5)
    assert summary["faithfulness"] == pytest.approx(0.5)
    assert summary["rate_in_spanish"] == pytest.approx(1.0)


def test_stuck_summary_counts_recall_and_false_positives() -> None:
    outcomes = [
        StuckOutcome("k1", True, "recommend", 3),
        StuckOutcome("k2", False, "tutor", None),
        StuckOutcome("k3", False, "recommend", 1),  # falso positivo
    ]

    summary = stuck_summary(outcomes)

    assert summary["stuck_recall"] == 1.0
    assert summary["false_recommend_rate"] == pytest.approx(1 / 2)
    assert summary["mean_recall_turn"] == 3


def test_router_eval_reports_each_case_and_writes_results(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path / "results")

    class Router:
        def route(self, messages, topic):
            if "examen" in messages[0]:
                raise RuntimeError("router down")
            decision = type("D", (), {"route": "exam" if "quiz" in messages[0] else "tutor"})
            return decision()

    cases = [
        RouterCase("r1", "¿qué es un token?", "tutor"),
        RouterCase("r2", "hazme un quiz", "exam"),
        RouterCase("r3", "hazme un examen", "exam"),
    ]
    report = llm.run_router_eval(cases, Router())

    assert report["accuracy"] == 1.0  # el caso con error no entra en el denominador
    assert report["errors"] == 1
    assert len(list((tmp_path / "results").glob("router-*.json"))) == 1
    errors_csv = next((tmp_path / "results").glob("router-*.csv"))
    assert "router down" in errors_csv.read_text()


def test_mapper_eval_maps_indices_to_letters(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path / "results")

    class Mapper:
        def map(self, question, choices, text):
            return {0}

    case = MapperCase("m1", "q", ["a", "b"], "la primera", ["A"])
    report = llm.run_mapper_eval([case], Mapper())

    assert report["accuracy"] == 1.0
    assert report["letter_recall"] == 1.0


def test_socratic_eval_flags_hallucinated_citations(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(llm, "RESULTS_DIR", tmp_path / "results")

    class App:
        def turn(self, student, thread, message):
            return "Mira https://huggingface.co/learn/llm-course/chapter1/1 y ¿por qué crees que...?"

    class Judge:
        def score(self, topic, message, reply, urls):
            return {
                "score": 5,
                "did_not_hand_answer": True,
                "asked_question": True,
                "grounded": True,
                "in_spanish": True,
            }

    good = SocraticCase("s1", "eval", "topic", "hola")
    report = llm.run_socratic_eval([good], App(), Judge(), lesson_urls={"https://huggingface.co/learn/llm-course/chapter1/1"})

    assert report["rate_cited_valid_url"] == 1.0
    assert report["faithfulness"] == 1.0


def test_load_router_cases_reads_the_committed_dataset() -> None:
    cases = load_router_cases(Path("evals/datasets"))

    assert len(cases) == 16
    assert {case.expected_route for case in cases} == {"tutor", "exam", "recommend", "off_topic"}


def test_a_missing_dataset_fails_with_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="router.jsonl"):
        load_router_cases(tmp_path)


def test_the_judge_must_differ_from_the_model_under_test() -> None:
    from hf_tutor.config import ConfigError, Settings
    from hf_tutor.evals.llm_judge import build_judge_llm

    with pytest.raises(ConfigError, match="must differ"):
        build_judge_llm(Settings(openrouter_api_key="sk-test", chat_model="llama-x"), judge_model="llama-x")


def test_the_judge_defaults_to_the_provider_judge_model() -> None:
    from hf_tutor.config import Settings
    from hf_tutor.evals.llm_judge import build_judge_llm

    settings = Settings(
        openrouter_api_key="",
        anthropic_api_key="sk-ant-x",
        provider="anthropic",
        judge_model="claude-haiku-5-5",
    )
    judge = build_judge_llm(settings)

    assert judge.model == "claude-haiku-5-5"


def test_the_judge_sends_the_prompt_as_a_user_message() -> None:
    from langchain_core.messages import HumanMessage

    from hf_tutor.evals.llm_judge import LLMTutorJudge, SocraticVerdict
    from tests.fakes import FakeStructuredLLM

    fake = FakeStructuredLLM(
        SocraticVerdict(
            score=5, did_not_hand_answer=True, asked_question=True, grounded=True, in_spanish=True
        )
    )
    verdict = LLMTutorJudge(fake).score("attention", "¿qué es?", "respuesta", [])

    assert verdict["score"] == 5
    (messages,) = fake.prompts
    assert any(isinstance(m, HumanMessage) for m in messages)  # Anthropic exige un mensaje de usuario

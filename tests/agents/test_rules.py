import pytest

from hf_tutor.agents.rules import decide_route, parse_letters


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("b", [1]),
        ("B)", [1]),
        ("A y C", [0, 2]),
        ("a, c", [0, 2]),
        ("a and c", [0, 2]),
        ("option b", [1]),
        ("opción C", [2]),
        ("the answer is b", [1]),
        ("c c", [2]),
        ("C y A", [0, 2]),
    ],
)
def test_parse_letters_reads_single_and_multiple_answers(text: str, expected: list[int]) -> None:
    assert parse_letters(text, 3) == expected


@pytest.mark.parametrize(
    "text",
    ["", "and", "d", "a mix of both", "I think it is about tokens", "no estoy seguro"],
)
def test_parse_letters_returns_none_when_the_text_is_not_only_letters(text: str) -> None:
    assert parse_letters(text, 3) is None


def test_awaiting_exam_overrides_the_router_and_keeps_struggle() -> None:
    assert decide_route("tutor", True, 5, exam_awaiting=True) == ("exam_grade", 5)
    assert decide_route("off_topic", False, 0, exam_awaiting=True) == ("exam_grade", 0)


def test_second_consecutive_confusion_routes_to_recommend() -> None:
    assert decide_route("tutor", True, 0, exam_awaiting=False) == ("tutor", 1)
    assert decide_route("tutor", True, 1, exam_awaiting=False) == ("recommend", 2)
    assert decide_route("tutor", True, 2, exam_awaiting=False) == ("recommend", 3)


def test_confusion_free_tutor_turn_resets_struggle() -> None:
    assert decide_route("tutor", False, 1, exam_awaiting=False) == ("tutor", 0)


def test_other_routes_pass_through_without_touching_struggle() -> None:
    assert decide_route("exam", False, 1, exam_awaiting=False) == ("exam_ask", 1)
    assert decide_route("off_topic", True, 1, exam_awaiting=False) == ("off_topic", 1)
    assert decide_route("recommend", False, 1, exam_awaiting=False) == ("recommend", 1)

from pathlib import Path

from hf_tutor.agents.quizzes import QuizBank


def test_load_reads_the_pipeline_record_format(quizzes: QuizBank) -> None:
    item = quizzes.pick(position=7, exclude=set())

    assert item is not None
    assert item.id == "llm-course:chapter1/7:0"
    assert item.question == "What does the attention mechanism do?"
    assert [c.text for c in item.choices][1] == "Weighs how relevant each token is to the others"
    assert item.correct_indices == [1]
    assert item.choices[0].explain == "Attention does not touch the vocabulary."


def test_pick_chooses_the_quiz_nearest_to_the_curriculum_position(quizzes: QuizBank) -> None:
    assert quizzes.pick(position=25, exclude=set()).local == "chapter2/9"
    assert quizzes.pick(position=10_030, exclude=set()).local == "unit1/quiz"


def test_pick_skips_asked_quizzes_and_falls_back_to_all_when_exhausted(quizzes: QuizBank) -> None:
    first = quizzes.pick(position=7, exclude=set())
    second = quizzes.pick(position=7, exclude={first.id})
    every_id = {"llm-course:chapter1/7:0", "llm-course:chapter2/9:0", "agents-course:unit1/quiz:0"}

    assert second.id != first.id
    assert quizzes.pick(position=7, exclude=every_id).id == first.id


def test_pick_without_a_position_returns_the_first_unasked_quiz(quizzes: QuizBank) -> None:
    assert quizzes.pick(position=None, exclude=set()).local == "chapter1/7"
    assert quizzes.pick(position=None, exclude={"llm-course:chapter1/7:0"}).local == "chapter2/9"


def test_a_missing_or_empty_file_gives_an_empty_bank(tmp_path: Path) -> None:
    assert QuizBank.load(tmp_path / "nope.jsonl").pick(position=3, exclude=set()) is None
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert QuizBank.load(empty).pick(position=3, exclude=set()) is None


def test_load_ignores_blank_lines(quiz_path: Path) -> None:
    lines = quiz_path.read_text(encoding="utf-8").splitlines()
    quiz_path.write_text("\n\n".join(lines) + "\n\n", encoding="utf-8")

    assert len(QuizBank.load(quiz_path).items) == len(lines)

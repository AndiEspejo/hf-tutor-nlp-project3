import json
from pathlib import Path

from hf_tutor.cli import main
from hf_tutor.config import Settings
from hf_tutor.corpus.index import CourseIndex
from hf_tutor.corpus.pipeline import build_corpus, run_ingest
from hf_tutor.corpus.sources import COURSES, CourseSource
from tests.fakes import HashingEmbedder

AGENTS_TOC = """\
- title: Unit 1. Introduction to Agents
  sections:
  - local: unit1/tools
    title: What are Tools?
  - local: unit1/quiz1
    title: Quick Quiz 1
"""

LLM_TOC = """\
- title: 1. Transformer models
  sections:
  - local: chapter1/4
    title: How do Transformers work?
"""

TOOLS_PAGE = "# What are Tools?\n\nA tool is a function given to the LLM.\n\n## Examples\n\nA calculator.\n"
QUIZ_PAGE = """\
# Quick Quiz 1

### Q1: What is a tool?

<Question
choices={[
{
text: "A function the agent can call",
explain: "Right.",
correct: true
},
{
text: "The model weights",
explain: "No."
}
]}
/>
"""
TRANSFORMERS_PAGE = '# How do Transformers work?[[x]]\n\n<Youtube id="abc" />\n\nAttention is key.\n'


def make_roots(tmp_path: Path) -> dict[str, Path]:
    agents = tmp_path / "agents" / "units" / "en"
    llm = tmp_path / "llm" / "chapters" / "en"
    (agents / "unit1").mkdir(parents=True)
    (llm / "chapter1").mkdir(parents=True)
    (agents / "_toctree.yml").write_text(AGENTS_TOC, encoding="utf-8")
    (agents / "unit1" / "tools.mdx").write_text(TOOLS_PAGE, encoding="utf-8")
    (agents / "unit1" / "quiz1.mdx").write_text(QUIZ_PAGE, encoding="utf-8")
    (llm / "_toctree.yml").write_text(LLM_TOC, encoding="utf-8")
    (llm / "chapter1" / "4.md").write_text(TRANSFORMERS_PAGE, encoding="utf-8")
    return {"agents-course": agents, "llm-course": llm}


def test_build_corpus_chunks_content_pages_and_extracts_quizzes(tmp_path: Path) -> None:
    corpus = build_corpus(make_roots(tmp_path))

    assert [lesson.local for lesson in corpus.lessons] == ["chapter1/4", "unit1/tools", "unit1/quiz1"]
    assert {chunk.local for chunk in corpus.chunks} == {"chapter1/4", "unit1/tools"}
    tools = [chunk for chunk in corpus.chunks if chunk.local == "unit1/tools"]
    assert [chunk.heading_path for chunk in tools] == ["What are Tools?", "What are Tools? > Examples"]
    assert tools[0].id == "agents-course:unit1/tools:0"
    assert tools[0].url == "https://huggingface.co/learn/agents-course/unit1/tools"
    transformers = next(chunk for chunk in corpus.chunks if chunk.local == "chapter1/4")
    assert transformers.text == "# How do Transformers work?\n\nAttention is key."

    assert len(corpus.quizzes) == 1
    quiz = corpus.quizzes[0]
    assert quiz.local == "unit1/quiz1"
    assert quiz.id == "agents-course:unit1/quiz1:0"
    assert quiz.question.question == "What is a tool?"
    assert quiz.question.correct_indices == [0]


def test_build_corpus_reports_lessons_without_a_source_file(tmp_path: Path) -> None:
    roots = make_roots(tmp_path)
    (roots["agents-course"] / "unit1" / "tools.mdx").unlink()

    corpus = build_corpus(roots)

    assert corpus.missing == ["agents-course:unit1/tools"]
    assert "unit1/tools" not in {chunk.local for chunk in corpus.chunks}


def test_run_ingest_writes_catalogs_and_builds_the_index(tmp_path: Path) -> None:
    roots = make_roots(tmp_path)
    settings = Settings(openrouter_api_key="", data_dir=tmp_path / "data")

    def fake_fetch(source: CourseSource, raw_dir: Path) -> Path:
        assert raw_dir == settings.data_dir / "raw"
        return roots[source.id]

    report = run_ingest(settings, HashingEmbedder(), fetch=fake_fetch)

    assert report.chunks == 3
    assert report.quizzes == 1
    lessons = json.loads((settings.data_dir / "lessons.json").read_text(encoding="utf-8"))
    assert [lesson["local"] for lesson in lessons] == ["chapter1/4", "unit1/tools", "unit1/quiz1"]
    quiz_lines = (settings.data_dir / "quizzes.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(quiz_lines[0])
    assert record["question"] == "What is a tool?"
    assert record["choices"][0] == {
        "text": "A function the agent can call",
        "explain": "Right.",
        "correct": True,
    }
    assert CourseIndex(settings.chroma_dir, HashingEmbedder()).count() == 3


def test_cli_lists_the_ingest_command(capsys) -> None:
    main([])

    assert "ingest" in capsys.readouterr().out


def test_known_courses_cover_both_sources() -> None:
    assert set(COURSES) == {"llm-course", "agents-course"}

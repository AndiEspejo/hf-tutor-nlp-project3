from hf_tutor.corpus.mdx import clean_mdx, parse_quiz

PAGE = """\
<!-- DISABLE-FRONTMATTER-SECTIONS -->

# How do Transformers work?[[how-do-transformers-work]]

<CourseFloatingBanner
    chapter={1}
    classNames="absolute z-10 right-0 top-0"
/>

<FrameworkSwitchCourse {fw} />

Transformers use **attention**.

<Youtube id="H39Z_720T5s" />

<div class="flex justify-center">
<img class="block dark:hidden" src="https://example.com/a.svg" alt="A chronology.">
</div>

> [!WARNING]
> This section is technical.

<Tip>
Tips keep their text.
</Tip>

```py
x = "<Youtube id='keep-me-in-code' />"
```
"""


def test_clean_mdx_removes_components_markup_and_anchors() -> None:
    cleaned = clean_mdx(PAGE)

    for removed in (
        "DISABLE-FRONTMATTER",
        "CourseFloatingBanner",
        "FrameworkSwitchCourse",
        "classNames",
        "<img",
        "<div",
        "[[how-do-transformers-work]]",
        "[!WARNING]",
        "<Tip>",
        'Youtube id="H39Z_720T5s"',
    ):
        assert removed not in cleaned


def test_clean_mdx_keeps_prose_headings_tips_and_code_blocks() -> None:
    cleaned = clean_mdx(PAGE)

    assert "# How do Transformers work?" in cleaned
    assert "Transformers use **attention**." in cleaned
    assert "> This section is technical." in cleaned
    assert "Tips keep their text." in cleaned
    assert "x = \"<Youtube id='keep-me-in-code' />\"" in cleaned
    assert "\n\n\n" not in cleaned


QUIZ = """\
# Ungraded quiz[[ungraded-quiz]]

### 1. Explore the Hub. What task does it perform?

<Question
\tchoices={[
\t\t{
\t\t\ttext: "Summarization",
\t\t\texplain: "Look again on the <a href=\\"https://huggingface.co/x\\">page</a>."
\t\t},
\t\t{
\t\t\ttext: "Text classification",
\t\t\texplain: "It is <em>natural language inference</em>.",
\t\t\tcorrect: true
\t\t}
\t]}
/>

### Q2: Which are tools?
Pick every valid option.

```py
search("weather")
```

<Question
choices={[
{
text: "A web search function",
explain: "Yes.",
correct : true
},
{
text: "A calculator",
explain: "Yes.",
correct: true
},
{
text: "The model weights",
explain: "No.",
correct: false
}
]}
/>
"""


def test_parse_quiz_extracts_stems_choices_and_correct_answers() -> None:
    questions = parse_quiz(QUIZ)

    assert len(questions) == 2
    first, second = questions
    assert first.question == "Explore the Hub. What task does it perform?"
    assert [choice.text for choice in first.choices] == ["Summarization", "Text classification"]
    assert [choice.correct for choice in first.choices] == [False, True]
    assert first.choices[0].explain == "Look again on the page."
    assert first.choices[1].explain == "It is natural language inference."


def test_parse_quiz_keeps_context_between_heading_and_choices() -> None:
    second = parse_quiz(QUIZ)[1]

    assert second.question.startswith("Which are tools?\nPick every valid option.")
    assert 'search("weather")' in second.question
    assert second.correct_indices == [0, 1]


def test_parse_quiz_returns_empty_list_for_regular_pages() -> None:
    assert parse_quiz(PAGE) == []

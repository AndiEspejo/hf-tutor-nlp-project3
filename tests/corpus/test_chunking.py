from hf_tutor.corpus.chunking import chunk_markdown

DOC = """\
# What are Tools?

Intro paragraph about tools.

## What are AI Tools?

A tool is a function given to the LLM.

### Examples

Web search and calculators.

## How do tools work?

```py
def calculator(a: int, b: int) -> int:

    return a * b
```

Tools are described in the system message.
"""


def test_chunk_markdown_splits_by_heading_and_tracks_heading_path() -> None:
    chunks = chunk_markdown(DOC, max_chars=2000)

    assert [chunk.heading_path for chunk in chunks] == [
        "What are Tools?",
        "What are Tools? > What are AI Tools?",
        "What are Tools? > What are AI Tools? > Examples",
        "What are Tools? > How do tools work?",
    ]
    assert chunks[1].text.startswith("## What are AI Tools?")
    assert "A tool is a function given to the LLM." in chunks[1].text


def test_chunk_markdown_never_splits_inside_a_code_block() -> None:
    chunks = chunk_markdown(DOC, max_chars=60, overlap=0)

    code_chunks = [chunk for chunk in chunks if "def calculator" in chunk.text]
    assert len(code_chunks) == 1
    assert "return a * b\n```" in code_chunks[0].text


def test_chunk_markdown_splits_long_sections_with_overlap_and_size_limit() -> None:
    paragraphs = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(10))
    chunks = chunk_markdown(f"# Long\n\n{paragraphs}", max_chars=400, overlap=1)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 400 for chunk in chunks)
    assert all(chunk.heading_path == "Long" for chunk in chunks)
    last_paragraph_of_first = chunks[0].text.split("\n\n")[-1]
    assert chunks[1].text.split("\n\n")[0] == last_paragraph_of_first


def test_chunk_markdown_drops_empty_sections() -> None:
    chunks = chunk_markdown("# Title\n\n## Empty\n\n## Filled\n\nContent.", max_chars=500)

    assert [chunk.heading_path for chunk in chunks] == ["Title > Filled"]

# hf-tutor

Multi-agent RAG tutor built with LangGraph. It teaches from the Hugging Face
[Agents Course](https://github.com/huggingface/agents-course) and
[NLP/LLM Course](https://github.com/huggingface/course) (both Apache-2.0).

A student chats with the tutor, which can:

- teach in **Socratic mode**: guiding questions grounded in the course, without handing over the answer;
- run **exam simulations** and grade the answers;
- **recommend earlier course material** when the student looks stuck.

In the background, an analyst agent extracts **insights for the teacher** from the chat activity.

Project 3 (AI Agents) of the NLP course, Universidad de Antioquia.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root (it is git-ignored):

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | yes | — | OpenRouter API key used for every LLM call |
| `HF_TUTOR_CHAT_MODEL` | no | `qwen/qwen-2.5-72b-instruct` | Model behind the tutor agents |
| `HF_TUTOR_JUDGE_MODEL` | no | `meta-llama/llama-3.3-70b-instruct` | Model used as LLM judge in the evals |
| `HF_TUTOR_EMBEDDING_MODEL` | no | `intfloat/multilingual-e5-small` | Local Hugging Face embedding model |
| `HF_TUTOR_DATA_DIR` | no | `data` | Where the corpus, vector index, checkpoints, and analytics live |
| `HF_TUTOR_LANGUAGE` | no | `es` | Language of the app labels and the tutor's fixed messages (`es` or `en`) |

## Usage

```bash
uv run hf-tutor --help
uv run hf-tutor ingest                                # once: fetch the courses and build the local index (no API key)
uv run hf-tutor chat [--student ID] [--thread ID]     # chat with the tutor; /exit or Ctrl-D to quit
uv run hf-tutor app [--port N]                        # Streamlit app: student chat + teacher panel
uv run hf-tutor eval retrieval [--k N] [--embedding-model NAME]   # offline retrieval eval (no API key)
```

`chat` needs `OPENROUTER_API_KEY` and an ingested index. Reuse the same `--thread` to resume a
conversation (checkpoints live in `HF_TUTOR_DATA_DIR/checkpoints.sqlite`). Every turn also writes an event to
`HF_TUTOR_DATA_DIR/analytics.sqlite` under `--student`, which feeds the teacher insights.

In the chat, ask a course question for **Socratic** tutoring, ask for a quiz ("quiz me on tokenizers") for an
**exam** question (answer with a letter such as `b` or `A y C`, free text, or `skip`), and the tutor
**recommends earlier lessons** when you report confusion twice in a row or miss exam answers.

### Streamlit app

`hf-tutor app` opens two pages (`--port` defaults to Streamlit's 8501):

- **Estudiante** (student): chat with the tutor. Set your student id in the sidebar, start a fresh thread with
  *Nueva conversación*, and answer exam questions in the chat (the open question stays visible in the sidebar).
  Lesson links cited by the tutor are listed under its reply. It needs `OPENROUTER_API_KEY` and an ingested
  index; if either is missing the page shows the error message instead of a traceback.
- **Docente** (teacher): insights from `HF_TUTOR_DATA_DIR/analytics.sqlite` — activity per student, topics with
  the most confusion, exam accuracy per topic, recommendations given, and recent misconceptions, with a student
  filter. It only reads the analytics database, so it needs no API key.

The fixed messages (exam instructions, feedback labels, skip and clarification prompts) follow
`HF_TUTOR_LANGUAGE`; the explanations of the gold exam answers are course content and stay in English.

### Retrieval evaluation

`hf-tutor eval retrieval` uses every question of `data/quizzes.jsonl` (the question stem only, no answer
choices) as a query against the index and reports hit@k, MRR@k, and precision@k for k = 1, 3, 5 (plus `--k`),
overall and per course, with the number of queries that have no relevant chunk in the top-k. Relevance is
approximate: a retrieved chunk is relevant when it has the quiz's course and unit (quiz pages are not indexed,
so a hit is always content from the unit the question was written for). Precision@k is the share of relevant
chunks among the chunks retrieved.

With `--embedding-model NAME` different from `HF_TUTOR_EMBEDDING_MODEL`, the command builds a separate index
under `HF_TUTOR_DATA_DIR/eval_indexes/<model>/` from `data/raw` (the main index is never touched) and reuses it
on later runs. Results go to `evals/results/retrieval-<model>.json` (metrics, model, k, dataset size,
timestamp) and `evals/results/retrieval-<model>-errors.csv` (one row per question: rank of the first relevant
chunk, empty when missing, and the top-3 retrieved `course:lesson=score`) for error analysis.

## Development

```bash
uv run pytest          # offline tests
uv run pytest -m live  # tests that call OpenRouter or the network
uv run ruff check .
```

Work is tracked in [`odd/tasks/hf-course-tutor.md`](odd/tasks/hf-course-tutor.md).

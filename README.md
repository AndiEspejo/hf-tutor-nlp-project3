# hf-tutor

Multi-agent RAG tutor built with LangGraph. It teaches from the Hugging Face
[Agents Course](https://github.com/huggingface/agents-course) and
[NLP/LLM Course](https://github.com/huggingface/course) (both Apache-2.0).

A student chats with the tutor, which can:

- teach in **Socratic mode**: guiding questions grounded in the course, without handing over the answer;
- run **exam simulations** and grade the answers;
- **recommend earlier course material** when the student looks stuck.

In the background, an analyst agent extracts **insights for the teacher** from the chat activity.

Every turn routes through a supervisor (an LLM router) to one specialist node, and every path ends in the analyst:

![Tutor graph](docs/graph-diagram.png)

The Mermaid source lives in [`docs/graph-diagram.mmd`](docs/graph-diagram.mmd); regenerate both with
`graph.get_graph().draw_mermaid_png()` on the compiled graph.

Project 3 (AI Agents) of the NLP course, Universidad de Antioquia.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root (it is git-ignored):

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `HF_TUTOR_PROVIDER` | no | `openrouter` | LLM provider for every agent: `openrouter` (open models) or `anthropic` (Claude) |
| `OPENROUTER_API_KEY` | when provider is `openrouter` | — | OpenRouter API key |
| `ANTHROPIC_API_KEY` | when provider is `anthropic` | — | Anthropic API key |
| `HF_TUTOR_CHAT_MODEL` | no | `qwen/qwen-2.5-72b-instruct` (`claude-sonnet-5-5` with `anthropic`) | Model behind the tutor agents |
| `HF_TUTOR_JUDGE_MODEL` | no | `meta-llama/llama-3.3-70b-instruct` (`claude-haiku-5-5` with `anthropic`) | Model used as LLM judge in the evals |
| `HF_TUTOR_EMBEDDING_MODEL` | no | `intfloat/multilingual-e5-small` | Local Hugging Face embedding model |
| `HF_TUTOR_DATA_DIR` | no | `data` | Where the corpus, vector index, checkpoints, and analytics live |
| `HF_TUTOR_DRIVE_REPORT` | no | `false` | `true` lets the tutor agent push/update the teacher report in Google Drive through the remote Drive MCP server (needs `HF_TUTOR_DRIVE_TOKEN`) |
| `HF_TUTOR_DRIVE_TOKEN` | when `HF_TUTOR_DRIVE_REPORT=true` | — | OAuth access token with Drive scopes (`drive.file` covers publishing the report) |
| `HF_TUTOR_DRIVE_MCP_URL` | no | `.../mcp/v1self` | Drive MCP endpoint; set `.../mcp/v1` when your client handles form elicitation |

## Usage

```bash
uv run hf-tutor --help
uv run hf-tutor ingest                                # once: fetch the courses and build the local index (no API key)
uv run hf-tutor chat [--student ID] [--thread ID]     # chat with the tutor; /exit or Ctrl-D to quit
uv run hf-tutor app [--port N]                        # Streamlit app: student chat + teacher panel
uv run hf-tutor eval retrieval [--k N] [--embedding-model NAME]   # offline retrieval eval (no API key)
```

The default provider is `openrouter` with an open model, which is what the assignment asks for ("Modelo abierto
de Hugging Face o API de OpenAI"). `HF_TUTOR_PROVIDER=anthropic` switches every agent to Claude for local work;
keep the open-model path as the path of the deliverable unless the professor accepts Claude.

`chat` needs the API key of the configured provider and an ingested index. Reuse the same `--thread` to resume a
conversation (checkpoints live in `HF_TUTOR_DATA_DIR/checkpoints.sqlite`). Every turn also writes an event to
`HF_TUTOR_DATA_DIR/analytics.sqlite` under `--student`, which feeds the teacher insights.

In the chat, ask a course question for **Socratic** tutoring, ask for a quiz ("quiz me on tokenizers") for an
**exam** question (answer with a letter such as `b` or `A y C`, free text, or `skip`), and the tutor
**recommends earlier lessons** when you report confusion twice in a row or miss exam answers.

### Streamlit app

`hf-tutor app` opens two pages (`--port` defaults to Streamlit's 8501):

- **Estudiante** (student): chat with the tutor. Set your student id in the sidebar, start a fresh thread with
  *Nueva conversación*, and answer exam questions in the chat (the open question stays visible in the sidebar).
  Lesson links cited by the tutor are listed under its reply. It needs the API key of the configured provider and
  an ingested index; if either is missing the page shows the error message instead of a traceback.
- **Docente** (teacher): insights from `HF_TUTOR_DATA_DIR/analytics.sqlite` — activity per student, topics with
  the most confusion, exam accuracy per topic, recommendations given, and recent misconceptions, with a student
  filter. It only reads the analytics database, so it needs no API key.

The interaction is Spanish only: the app labels, the tutor's fixed messages (exam instructions, feedback
labels, skip and clarification prompts) and the tutor replies are in Spanish. Course content taken from the
Hugging Face courses (lesson titles, URLs, quoted excerpts) and the explanations of the gold exam answers stay
in English, and the exam feedback labels them as such.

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

### LLM evals

`hf-tutor eval <name>` runs the four LLM-based evaluations against the gold datasets in `evals/datasets/`
(committed). Each run costs real LLM calls; use `--limit N` to run only the first N cases. Results go to
`evals/results/<eval>-<timestamp>.json` + `-errors.csv` (one row per case with the observed output).

- `hf-tutor eval router` — supervisor routing accuracy over 16 gold messages (tutor/exam/recommend/off_topic),
  with a per-expected-route breakdown. Errors (API failures) are excluded from the denominator and reported.
- `hf-tutor eval mapper` — free-text exam answer mapping over 7 gold cases: strict set accuracy (the exact
  set of letters), per-letter recall, and extra-letter count.
- `hf-tutor eval socratic [--judge-model NAME]` — one real tutoring turn per gold prompt, judged by an
  **independent judge model** on a 5-point rubric (does not hand the answer, asks a question, grounded,
  cites a real course URL, Spanish). Faithfulness = grounded AND every cited URL is a real lesson URL from
  the corpus catalog. The judge never runs on the chat model under test (a same-model judge inflates
  its own scores): it defaults to `HF_TUTOR_JUDGE_MODEL` (`claude-haiku-5-5` with Anthropic). Known
  caveat, documented in `evals/results/ANALYSIS.md`: a judge from the same model family as the model
  under test can inflate the rubric through family self-preference; an OpenRouter open model is the
  stricter alternative.
- `hf-tutor eval stuck` — replays gold transcripts (stuck vs calm student) turn by turn through the real
  graph and measures stuck-recall (did the tutor route to a recommendation?) and the false-recommend rate
  on calm transcripts.

### Autonomous Drive reporting (teacher)

With `HF_TUTOR_DRIVE_REPORT=true` the tutor graph gains a `reporter` step after the analyst: on turns the
agent deems worth reporting (a graded exam, confusion or a misconception, a recommendation given), it
publishes/updates a **"hf-tutor — Reporte del docente"** markdown file in your Google Drive (activity per
student, confusion by topic, exam accuracy, recommendations, recent misconceptions). Turn ends never wait
on Drive: any failure is logged and the student turn completes normally.

One-time setup on your own (Google docs: an agent must not do the OAuth setup): enable `drive.googleapis.com`
and `drivemcp.googleapis.com` in a Google Cloud project, create an OAuth client with "Use this client for an
AI-powered agent", grant the Drive scope, and put the access token in `.env` as `HF_TUTOR_DRIVE_TOKEN`.
Without it, nothing changes: the reporter never runs and the graph behaves as before.

## Development

```bash
uv run pytest          # offline tests
uv run pytest -m live  # tests that call an LLM provider (OpenRouter/Anthropic) or the network
uv run ruff check .
```

Work is tracked in [`odd/tasks/hf-course-tutor.md`](odd/tasks/hf-course-tutor.md).

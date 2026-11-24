# hf-course-tutor

Multi-agent RAG tutor (LangGraph) over the Hugging Face Agents and NLP/LLM courses, for Project 3 (AI Agents, Part 2).
Student chat with Socratic tutoring, exam simulation, and recommendation of earlier material; teacher insights extracted from chat activity.

## Specs

- S1 Idea (user): "Un RAG multiagente cuya fuente de informacion sean videos/cursos de la API de codecademy u otra que sea publica." Corpus decision: Hugging Face Agents Course + NLP/LLM Course (Transformers), Apache-2.0 markdown ordered by `_toctree.yml`.
- S2 Framework: "usar langraph como sistema multiagente". Professor explicitly approved LangGraph instead of smolagents.
- S3 Modes (user): "de modo que el estudiante en un chat pueda: usar modo socratico para aprender, realizar simulaciones de examen (prueba de aprendizaje)".
- S4 Teacher insights (user): "dependdiendo de las acciones que se tomen en el chat se extraiga informacion que puede ser util para el docente".
- S5 Recommendation (user): "recomendar material de un curso anterior al estudiante si este esta atascado".
- S6 LLM: "Open router API". Embeddings run locally with an open Hugging Face model.
- S7 Interface: "Streamlit".
- S8 Scope (user): "Solo pero necesito algo COMPLETO, que incluya evals, y todo".
- S9 Assignment minimums (verbatim): "Un agente funcional implementado con: smolagents, LangChain, o arquitectura equivalente." / "Uso de al menos un LLM: Modelo abierto de Hugging Face o API de OpenAI." / "Integración de al menos una herramienta externa" / "Interfaz mínima: CLI, notebook, API o aplicación web sencilla." / "Evaluación experimental: métricas, ejemplos, análisis de errores" / "Informe técnico (notebook) y sustentación." / "Analizar limitaciones éticas, técnicas y de seguridad de los agentes inteligentes."
- S10 Closing gate (user, workflow): "quisiera que SIEMPRE antes de cerrar un feature, se hiciera un e2e usando playwright o similar, si falla algo, se devuelve a desarrollo."

## Tasks

- [x] T1 S6,S8 — Setup: git repo, uv project, package layout, config (env vars documented in README), test runner. Route: inline. Commit: b840eab
- [x] T2 S1,S5 — Ingestion: fetch both courses, parse `_toctree.yml` order, chunk markdown with metadata (course, unit, section, order), local multilingual embeddings, Chroma index. Route: inline. Commit: 47bb079
- [x] T3 S2,S3,S4,S5,S6 — LangGraph: state, supervisor router, Socratic tutor (RAG), examiner, recommender, analyst; SQLite checkpointer; CLI. Route: worker. Commit: a099038
- [x] T4 S4,S7 — Streamlit: student chat + teacher panel; es/en scaffolding. Route: worker + parent fix. Commit: 9c56ae4 (localization, analytics), 6143700 (app)
- [x] T5a S8,S9 — Retrieval eval (offline, no LLM): quiz questions as queries, unit-level relevance, hit@k/MRR per course, embedding model comparison, per-item error file. Route: worker. Commit: —
- [ ] T5b S8,S9 — LLM evals: router accuracy, Socratic LLM-judge, stuck detection, exam grading, RAG faithfulness; error analysis. Route: —. Commit: —
- [ ] T6 S9 — Technical report notebook: architecture, decisions, results, limitations, ethics. Route: inline. Commit: —
- [ ] T7 S10 — E2E (Playwright) over the Streamlit app before closing. Route: inline. Commit: —

## Log

- L1 (user, 2026-11-24): "Un RAG multiagente cuya fuente de informacion sean videos/cursos de la API de codecademy u otra que sea publica. Cual es la idea, usar langraph como sistema multiagente de modo que el estudiante en un chat pueda: usar modo socratico para aprender, realizar simulaciones de examen (prueba de aprendizaje), la idea es que dependdiendo de las acciones que se tomen en el chat se extraiga informacion que puede ser util para el docente, asi como recomendar material de un curso anterior al estudiante si este esta atascado."
- L2 (user): professor approved LangGraph. Corpus option 1 (HF courses): Agents Course + NLP/LLM Course. LLM: "Open router API". UI: Streamlit. "Solo pero necesito algo COMPLETO, que incluya evals, y todo".
- L3 (user): approved the 6-phase plan ("Si").
- L4 (evidence): Gentle safety policy blocks writing `.env.example`; env vars are documented in README instead and the user creates `.env`. T1 checks: 4 tests pass, ruff check/format clean, `hf-tutor --help` runs.
- L5 (evidence, T2): `hf-tutor ingest` indexed 1478 chunks from 173 lessons and extracted 172 quiz questions (all with a correct answer) in 72s on CPU. 27 offline tests pass. Cross-lingual retrieval probe: Spanish queries hit the right English lessons (top-1 cosine 0.86-0.93). e5 scores are compressed, so rank instead of thresholding. Known miss: "how to use tools in smolagents" ranks the "Why smolagents" page above the tools page.
- L6 (decision, T3): LangGraph `StateGraph` owns explicit routing (supervisor + specialist nodes). Only the Socratic tutor needs an autonomous tool loop; it uses `langchain.agents.create_agent` instead of Deep Agents, because the Deep Agents harness adds tools and prompt overhead that reduce tool-calling reliability with open models on OpenRouter and add noise to evals.
- L7 (design, T3; parent decision, binding for the T3 worker):
  - Package `src/hf_tutor/agents/`. LangGraph `StateGraph` with state: `messages` (add_messages), `student_id`, `route`, `topic`, `topic_position` (int|None, curriculum position of the current topic), `struggle` (int, consecutive confusion/wrong-answer signals), `exam` (active question dict or None: quiz id, question, choices, correct indices, awaiting_answer).
  - Nodes: `supervisor` -> one of `tutor`, `exam_ask`, `exam_grade`, `recommend`, `off_topic`; every path ends in `analyst` -> END.
  - Deterministic routing rules live in workflow code, not prompts: an exam awaiting an answer routes to `exam_grade`; when the router flags confusion and `struggle >= 2`, route to `recommend` (S5) and reset `struggle` after recommending. Otherwise use the router's route.
  - `supervisor`: LLM router with structured output `{route: tutor|exam|recommend|off_topic, topic: str, confusion: bool}`; resolves `topic_position` with `CourseIndex.search(topic, k=1)`.
  - `tutor` (S3 Socratic): `langchain.agents.create_agent` with tools `search_course(query, course=None)` (returns excerpts with section title + URL) and `search_earlier_lessons(query)` (uses `before_position=topic_position`). Socratic system prompt: guide with questions and hints grounded in retrieved material, never hand over the final answer outright, cite lesson URLs, reply in the student's language.
  - `exam_ask` (S3 exam): prefer a gold question from `data/quizzes.jsonl` closest to the topic (semantic match on question text, or nearest curriculum position); present it as lettered choices; set `exam.awaiting_answer`. `exam_grade`: letters parsed deterministically (e.g. "b", "A y C"); free text mapped to choices by the LLM; feedback uses the gold `explain` fields; wrong answer increments `struggle`, correct resets it.
  - `recommend` (S5): `CourseIndex.search_lessons(topic, k=3, before_position=topic_position)`; short encouraging message with lesson titles + URLs.
  - `off_topic`: polite redirect to course topics, no retrieval.
  - `analyst` (S4): structured extraction per turn `{topic, confusion: bool, misconception: str|None, sentiment}` plus the route and exam result, written to an `AnalyticsStore` (SQLite table `events` in `data/analytics.sqlite`, keyed by student_id and thread_id, timestamped) with query helpers for the teacher panel (events per student, topics with most confusion, exam accuracy per topic, recommendations given).
  - LLM access only through narrow injected interfaces (router, tutor agent runnable, free-text answer mapper, message writer, analyst extractor) collected in a deps object, so graph wiring and the deterministic rules are tested offline with fakes; production implementations use `ChatOpenAI(base_url=settings.openrouter_base_url, api_key=settings.openrouter_api_key, model=settings.chat_model)`; structured output via `with_structured_output(..., method="function_calling")` (open models on OpenRouter).
  - Checkpointer: `SqliteSaver` at `settings.checkpoint_db`; thread_id = conversation id.
  - CLI: `hf-tutor chat [--student ID] [--thread ID]` interactive loop (exit on `/exit` or EOF); requires OPENROUTER_API_KEY. Update README usage and `hf-tutor --help`.
- L8 (evidence, T3): implemented by worker mwuaojho-1-efn3 per L7, verified by parent: 108 offline tests pass (27 prior + 81 new), ruff clean, `hf-tutor chat` without a key exits 1 with the ConfigError message. Accepted interpretations: the 2nd consecutive confused tutor turn routes to `recommend`; a confusion-free tutor turn resets `struggle`; `skip`/`/skip` closes an open exam ungraded; unmappable answers re-prompt; `exam_ask` picks the gold question nearest the topic's curriculum position; analyst failures still store the event with null analysis. Open: (a) exam scaffolding text is English-only, to localize in T4; (b) the live OpenRouter smoke test has not run (no API key yet); (c) router/tutor prompt behavior is unproven against real models until T5.
- L9 (design, T4; parent decision, binding for the T4 worker):
  - Streamlit app in `src/hf_tutor/app/` (entry `streamlit_app.py`), launched with `hf-tutor app [--port N]` (wraps `streamlit run`); update README usage and `hf-tutor --help`.
  - Two pages via `st.navigation`: **Estudiante** (student) and **Docente** (teacher).
  - Student page: student id input in the sidebar, "Nueva conversación" button (new thread id), chat history from the graph checkpoint for the current thread, `st.chat_input` sending one turn through the existing `chat_turn`; show retrieved lesson links when the reply cites them; show the active exam question choices clearly. The compiled graph and deps are built once with `st.cache_resource`.
  - Teacher page (S4): reads only `AnalyticsStore` query helpers: per-student activity table, topics with most confusion, exam accuracy per topic, recommendations given, recent misconceptions; student filter; simple charts (`st.bar_chart`). Empty-state message when there are no events.
  - Localization (fixes L8 open item a): deterministic scaffolding strings (exam question header/instructions, correct/incorrect feedback labels, clarification and skip messages, off-topic fallback) come from a small catalog keyed by language; new setting `HF_TUTOR_LANGUAGE` (`es` default, `en` supported) added to `Settings`/`load_settings` and the README env table. Gold `explain` text stays in English (course content) and is labeled as such.
  - Missing API key or empty index: the app shows the exact error message with `st.error` and stops, never a traceback.
  - Tests: Streamlit `AppTest` (streamlit.testing.v1) with fake deps injected (no network): student turn renders the reply; new conversation clears history; teacher page renders aggregates from a seeded AnalyticsStore and the empty state; error state for missing key. Plus unit tests for the language catalog and the new setting.
- L10 (evidence, T4): implemented by worker mwub0na6-2-tvs3 per L9. Parent found by a real launch that Streamlit's first-run email prompt blocks `hf-tutor app`; fixed by always passing `--server.headless true --browser.gatherUsageStats false` (RED: 2 CLI tests failed first). Real boot: health ok after 2s, `/` and `/docente` HTTP 200. 153 offline tests pass; slice 9c56ae4 alone passes 128. Teacher page works without an API key; student page shows st.error for a missing key or empty index. Open: live OpenRouter flow still unproven (L8 b, c).
- L11 (design, T5a; parent decision, binding for the T5a worker):
  - Package `src/hf_tutor/evals/`; command `hf-tutor eval retrieval [--k 5] [--embedding-model NAME]`; update README and `hf-tutor --help`.
  - Dataset: every record in `data/quizzes.jsonl`. Query = the question stem only (what a student would ask), not the answer choices.
  - Relevance (approximate, documented as such): a retrieved chunk is relevant when it has the quiz's `course` and `unit_title`. Quiz pages are not indexed, so a hit is always content from the quiz's unit.
  - Metrics over k=1,3,5 (and the given `--k`): hit@k, MRR@k, precision@k (share of relevant chunks in top-k); overall and per course; plus the count of queries with zero relevant hits in top-k.
  - Embedding comparison: with `--embedding-model` different from the configured one, build a separate index under `data/eval_indexes/<sanitized model name>/` (reuse `build_corpus` on `data/raw`, never touch the main index) and evaluate it; reuse that index if it already exists.
  - Outputs: `evals/results/retrieval-<sanitized model>.json` (metrics, model, k, dataset size, timestamp) and `evals/results/retrieval-<sanitized model>-errors.csv` (quiz id, course, unit, question, rank of first relevant hit or empty, top-3 retrieved course:local with scores) for error analysis. `evals/results/` is committed; `data/` stays ignored.
  - Metric functions are pure and unit-tested with hand-computed examples (including no relevant hit and ties); the runner is tested with HashingEmbedder and a tiny fixture corpus; no network or model download in tests.
- L12 (evidence, T5a): worker mwubddkd-3-i013 per L11; parent re-ran checks: 178 offline tests pass, ruff clean. Real results over 172 quiz questions (unit-level relevance, lower bound): multilingual-e5-small hit@1 0.640, hit@5 0.808, MRR@5 0.703 (agents-course hit@5 0.949; llm-course hit@5 0.767); paraphrase-multilingual-MiniLM-L12-v2 hit@1 0.605, hit@5 0.709, MRR@5 0.644; e5 wins on every metric and course. Worst misses retrieve the same topic from another unit (Dataset.map batched, Accelerate, dynamic padding, generic tools page vs LlamaIndex unit, Agentic RAG across units). Precision@k divides by retrieved chunks when fewer than k exist.

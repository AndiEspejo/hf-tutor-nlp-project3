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

- [ ] T1 S6,S8 — Setup: git repo, uv project, package layout, config/.env.example, test runner. Route: inline. Commit: —
- [ ] T2 S1,S5 — Ingestion: fetch both courses, parse `_toctree.yml` order, chunk markdown with metadata (course, unit, section, order), local multilingual embeddings, Chroma index. Route: inline. Commit: —
- [ ] T3 S2,S3,S4,S5,S6 — LangGraph: state, supervisor router, Socratic tutor (RAG), examiner, recommender, analyst; SQLite checkpointer; CLI. Route: inline. Commit: —
- [ ] T4 S4,S7 — Streamlit: student chat + teacher panel. Route: inline. Commit: —
- [ ] T5 S8,S9 — Evals: labeled datasets; RAG, router, Socratic LLM-judge, stuck detection, exam quality; error analysis. Route: inline. Commit: —
- [ ] T6 S9 — Technical report notebook: architecture, decisions, results, limitations, ethics. Route: inline. Commit: —
- [ ] T7 S10 — E2E (Playwright) over the Streamlit app before closing. Route: inline. Commit: —

## Log

- L1 (user, 2026-11-24): "Un RAG multiagente cuya fuente de informacion sean videos/cursos de la API de codecademy u otra que sea publica. Cual es la idea, usar langraph como sistema multiagente de modo que el estudiante en un chat pueda: usar modo socratico para aprender, realizar simulaciones de examen (prueba de aprendizaje), la idea es que dependdiendo de las acciones que se tomen en el chat se extraiga informacion que puede ser util para el docente, asi como recomendar material de un curso anterior al estudiante si este esta atascado."
- L2 (user): professor approved LangGraph. Corpus option 1 (HF courses): Agents Course + NLP/LLM Course. LLM: "Open router API". UI: Streamlit. "Solo pero necesito algo COMPLETO, que incluya evals, y todo".
- L3 (user): approved the 6-phase plan ("Si").

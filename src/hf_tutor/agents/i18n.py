"""Message catalog for the deterministic scaffolding and the app labels, keyed by language."""

from __future__ import annotations

SUPPORTED_LANGUAGES = ("es", "en")
DEFAULT_LANGUAGE = "es"

CATALOG: dict[str, dict[str, str]] = {
    "es": {
        # exam scaffolding and fixed tutor messages
        "question_header": "Pregunta",
        "reply_one": "Responde con la letra de tu respuesta.",
        "reply_many": (
            "Responde con las letras de todas las respuestas correctas (selecciona todas las que apliquen)."
        ),
        "correct": "¡Correcto!",
        "incorrect": "No del todo.",
        "correct_answer": "Respuesta correcta",
        "explain_label": "Explicación del curso (en inglés):",
        "no_questions": "Todavía no hay preguntas de examen disponibles; ejecuta `hf-tutor ingest` primero.",
        "no_material": "No encontré material previo sobre este tema; sigamos con la lección actual.",
        "skipped": "De acuerdo, omitimos esta pregunta.",
        "unclear": (
            "No pude saber qué opción elegiste. "
            'Responde con una letra (A-{last}) o escribe "saltar" para dejar esta pregunta.'
        ),
        "off_topic_fallback": (
            "Solo puedo ayudarte con los temas de los cursos de Hugging Face (NLP/LLM y Agents); "
            "¿sobre cuál quieres aprender?"
        ),
        # app
        "page_student": "Estudiante",
        "page_teacher": "Docente",
        "student_id": "ID de estudiante",
        "new_conversation": "Nueva conversación",
        "chat_placeholder": "Escribe tu mensaje",
        "cited_lessons": "Lecciones citadas",
        "active_exam": "Examen activo",
        "active_exam_hint": 'Responde en el chat con la letra de tu respuesta, o escribe "saltar".',
        "turn_error": "No pude responder: {error}",
        "teacher_title": "Panel del docente",
        "teacher_empty": (
            "Todavía no hay actividad de estudiantes. Cuando alguien converse con el tutor, "
            "aquí aparecerán los datos."
        ),
        "student_filter": "Estudiante",
        "filter_all": "Todos",
        "metric_events": "Eventos",
        "metric_students": "Estudiantes",
        "section_activity": "Actividad por estudiante",
        "section_confusion": "Temas con más confusión",
        "section_exams": "Precisión en exámenes por tema",
        "section_recommendations": "Recomendaciones entregadas",
        "section_misconceptions": "Errores conceptuales recientes",
        "no_recommendations": "Todavía no hay recomendaciones.",
        "no_confusion": "Todavía no hay temas con confusión.",
        "no_exams": "Todavía no hay exámenes calificados.",
        "no_misconceptions": "Todavía no hay errores conceptuales registrados.",
        "col_student": "Estudiante",
        "col_events": "Eventos",
        "col_last_seen": "Última actividad",
        "col_topic": "Tema",
        "col_confusions": "Confusiones",
        "col_attempts": "Intentos",
        "col_correct": "Aciertos",
        "col_accuracy": "Precisión",
        "col_lesson": "Lección",
        "col_url": "URL",
        "col_date": "Fecha",
        "col_misconception": "Error conceptual",
    },
    "en": {
        "question_header": "Question",
        "reply_one": "Reply with the letter of your answer.",
        "reply_many": "Reply with the letters of all correct answers (select all that apply).",
        "correct": "Correct!",
        "incorrect": "Not quite.",
        "correct_answer": "Correct answer",
        "explain_label": "",
        "no_questions": "There are no exam questions available yet; run `hf-tutor ingest` first.",
        "no_material": (
            "I couldn't find earlier material for this topic; let's keep going with the current lesson."
        ),
        "skipped": "Okay, skipping this question.",
        "unclear": (
            "I couldn't tell which option you chose. "
            'Reply with a letter (A-{last}), or say "skip" to leave this question.'
        ),
        "off_topic_fallback": (
            "I can only help with the Hugging Face NLP/LLM and Agents course topics; "
            "which one would you like to learn about?"
        ),
        "page_student": "Student",
        "page_teacher": "Teacher",
        "student_id": "Student ID",
        "new_conversation": "New conversation",
        "chat_placeholder": "Type your message",
        "cited_lessons": "Cited lessons",
        "active_exam": "Active exam",
        "active_exam_hint": 'Reply in the chat with the letter of your answer, or say "skip".',
        "turn_error": "I couldn't answer: {error}",
        "teacher_title": "Teacher dashboard",
        "teacher_empty": (
            "There is no student activity yet. Once someone chats with the tutor, the data will show up here."
        ),
        "student_filter": "Student",
        "filter_all": "All",
        "metric_events": "Events",
        "metric_students": "Students",
        "section_activity": "Activity per student",
        "section_confusion": "Topics with the most confusion",
        "section_exams": "Exam accuracy per topic",
        "section_recommendations": "Recommendations given",
        "section_misconceptions": "Recent misconceptions",
        "no_recommendations": "No recommendations yet.",
        "no_confusion": "No topics with confusion yet.",
        "no_exams": "No graded exams yet.",
        "no_misconceptions": "No misconceptions recorded yet.",
        "col_student": "Student",
        "col_events": "Events",
        "col_last_seen": "Last activity",
        "col_topic": "Topic",
        "col_confusions": "Confusions",
        "col_attempts": "Attempts",
        "col_correct": "Correct",
        "col_accuracy": "Accuracy",
        "col_lesson": "Lesson",
        "col_url": "URL",
        "col_date": "Date",
        "col_misconception": "Misconception",
    },
}


def text(language: str, key: str, **values: object) -> str:
    """The message `key` in `language`, with `{placeholders}` filled from `values`."""
    if language not in CATALOG:
        raise ValueError(f"unsupported language {language!r}; use one of: {', '.join(SUPPORTED_LANGUAGES)}")
    return CATALOG[language][key].format(**values)

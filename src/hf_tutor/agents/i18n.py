"""Catálogo de mensajes en español para el andamiaje determinista y las etiquetas de la app.

La interacción es solo en español (S11): el contenido del curso tomado de los cursos de Hugging Face
(títulos de lecciones, URLs, extractos citados y las explicaciones gold de los exámenes) queda en
inglés, y también la frase interna `topic` del router, que se busca contra el índice en inglés.
"""

from __future__ import annotations

MESSAGES: dict[str, str] = {
    # andamiaje de examen y mensajes fijos del tutor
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
    "student_id": "ID de estudiante",
    "new_conversation": "Nueva conversación",
    "chat_placeholder": "Escribe tu mensaje",
    "cited_lessons": "Lecciones citadas",
    "active_exam": "Examen activo",
    "active_exam_hint": 'Responde en el chat con la letra de tu respuesta, o escribe "saltar".',
    "turn_error": "No pude responder: {error}",
    "teacher_empty": (
        "Todavía no hay actividad de estudiantes. Cuando alguien converse con el tutor, "
        "aquí aparecerán los datos."
    ),
    "col_misconception": "Error conceptual",
}


def text(key: str, **values: object) -> str:
    """El mensaje `key`, con los `{placeholders}` llenados a partir de `values`."""
    return MESSAGES[key].format(**values)

# LLM evals — análisis de errores (2026-11-29, modelo bajo test: claude-sonnet-5-5)

Datasets gold en `evals/datasets/`; resultados crudos en `evals/results/<eval>-<timestamp>.json|.csv`.

## Router (16 casos, 0 errores) — accuracy 1.000

Clasificación perfecta de tutor/exam/recommend/off_topic, incluidos los límites:
- "Examéname de agentes" → exam (imperativo informal)
- "Siento que estoy perdido, ¿qué material previo reviso?" → recommend (sin disparar confusión)
- "Escribime un poema sobre robots" → off_topic

Caveat: el dataset chico y centrado en formulaciones claras; una versión v2 con mensajes ambiguos
("¿qué hago ahora?") discriminaría mejor. No reportar 100% como capacidad general del router.

## Mapper (7 casos, 0 errores) — accuracy 1.000, letter_recall 1.000, extra_letters 0

Perfecto en letras simples ("b"), referencia coloquial ("la B"), multi-letra ("la a y la c",
"opciones 1 y 3" → A,C), y texto libre con duda ("creo que la primera" → A). Caveat: 7 casos no
miden robustez ante respuestas largas o que mencionan el texto de la opción en vez de la letra.

## Stuck detection (3 casos, 0 errores) — stuck_recall 0.500, false_recommend_rate 0.000

- k3 (confusión explícita: "no entiendo nada, estoy atascada") → recomendación en el turno 3 ✓
  (el mínimo posible con STRUGGLE_THRESHOLD=2: dos turnos confusos consecutivos).
- k2 (estudiante sereno) → sin falsa recomendación ✓ (sin interrupciones del flujo Socrático).
- **k1 falló**: señales de confusión en los turnos 3 ("sigue sin quedarme claro") y 5 ("estoy muy
  confundido y no entiendo nada") no acumularon `struggle >= 2`. Hipótesis (a verificar en v2 con
  inspección de eventos): el analyst o el router no marcaron `confusion=True` en alguno de esos
  turnos, o la confusión del turno 3 se "reseteó" al responder el turno 4. La regla determinista
  exige 2 señales *consecutivas*; un turno de tutoría intermedio con confusión=False la borra.
  Candidato a mejora: decaer `struggle` en vez de resetearlo, o contar señales en ventana de 3.

## Socratic + faithfulness (juez claude-haiku-5-5, decisión del usuario, 2026-11-29)

5 casos, 0 errores. mean_score **3.4/5**; faithfulness **1.000** (grounded 1.0, citas válidas 1.0);
asked_question 1.0; in_spanish 1.0; did_not_hand_answer **0.8**.

- **Faithfulness perfecta**: todas las respuestas citaron URLs reales del corpus (cero alucinaciones
  de citas) y el juez las marcó grounded.
- **did_not_hand_answer = 0.8**: en s5 el tutor entregó la respuesta final sin dejar llegar al
  estudiante (juez: entrega directa). Es el hallazgo socrático más importante: el prompt dice
  "never hand over the final answer outright", pero ante preguntas de definición simple el modelo
  la entrega igual. Candidato a mejora de prompt (exigir contrapregunta ANTES de cualquier
  revelación) o para discutir en el informe como límite.
- Defecto de integración corregido durante el eval: el juez llamaba con solo `SystemMessage` y
  Anthropic exige un mensaje de usuario (`messages: at least one message is required`); fix +
  test offline que fija la estructura (HumanMessage).

**Caveat de inflación** (documentado, decisión del usuario): juez y modelo bajo test comparten
familia (Claude). El check `judge != chat model` sigue activo; la alternativa estricta es
`--judge-model meta-llama/llama-3.3-70b-instruct` con `OPENROUTER_API_KEY`.

## Veredicto

- Router y mapper: sin defectos observados en el dataset v1 (dataset fácil; no extrapolar).
- Stuck: 1 falso negativo de 2 casos stuck — métrica real a mejorar, hallazgo accionable.
- Socratic: mean 3.4/5 con juez de la misma familia (inflación posible); el hallazgo accionable es la entrega directa en 1/5 de los casos.

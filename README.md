# Proyecto 3: RAG multiagente como tutor de los cursos de Hugging Face

Este proyecto construye un **tutor conversacional** sobre los cursos de Hugging Face
[*Agents*](https://huggingface.co/learn/agents-course) y [*NLP/LLM*](https://huggingface.co/learn/llm-course)
(ambos Apache-2.0) usando una arquitectura **RAG multiagente con LangGraph**. Un estudiante conversa en
español con un chatbot que guía con preguntas (modo socrático), aplica simulacros de examen con preguntas
reales de los cursos, recomienda material de unidades anteriores cuando detecta que el estudiante se atascó,
y extrae insights útiles para el docente a partir del chat — que además **el propio agente decide cuándo
publicar/actualizar como reporte en Google Drive** (integración con el servidor MCP remoto de Drive).
Las tres bases de datos —el corpus de los dos cursos, sus 172 preguntas de *quiz* y los transcripts de
conversaciones— se procesaron de punta a punta: ingesta, indexación vectorial, grafo de agentes y
evaluación experimental.

El desarrollo completo está en el notebook
[`notebooks/informe-tecnico.ipynb`](./notebooks/informe-tecnico.ipynb)
([abrir en Google Colab](https://colab.research.google.com/github/AndiEspejo/hf-tutor-nlp-project3/blob/main/notebooks/informe-tecnico.ipynb)),
con espejo legible en [`INFORME.md`](./INFORME.md) y la versión PDF de entrega en
[`docs/hf-tutor-informe.pdf`](./docs/hf-tutor-informe.pdf) (incluye consideraciones éticas y el
mapeo contra la rúbrica del proyecto).

## Certificación del material que usa este tutor 🎓

Quien construyó este proyecto completó el mismo curso que el tutor usa como material. Certificados
oficiales de Hugging Face (2026-11-30):

| Certificado | Alcance | Emisión |
|---|---|---|
| **Certificate of Achievement — Fundamentals of Agents** | Unidad 1: *Foundations of Agents* (quiz ≥80%) | 2026-11-30 |
| **Certificate of Excellence — Agents Course completo** | El Agents Course de Hugging Face completo | 2026-11-30 |

![Certificate of Achievement — Fundamentals of Agents](docs/certificates/unit1-achievement.png)
![Certificate of Excellence — Agents Course](docs/certificates/agents-course-excellence.png)

La **presentación del proyecto** (con los certificados incluidos) está en el video:
[Proyecto 3 NLP — presentación](https://www.youtube.com/watch?v=5b-T6jERj-4).

## Problemas abordados

| Componente | Tipo de problema | Fuente de datos | Entrada → salida | Implementación |
| :--- | :--- | :--- | :--- | :--- |
| Tutor socrático (RAG) | Generación aumentada con recuperación | Chat del estudiante | Pregunta → respuesta guiada con citas al curso | LangGraph + LLM (OpenRouter/Claude) + índice e5 |
| Simulacros de examen | Evaluación de aprendizaje | 172 *quizzes gold* extraídos de los cursos | Tema → pregunta de examen y nota con explicación | Preguntas reales + parser determinista de letras |
| Recomendación de prerrequisitos | Detección de atasco | Historial de turno (estado `struggle`) | Confusión en ≥2 turnos → lecciones previas del mismo hilo | Detección + búsqueda con posición curricular |
| Insights para el docente | Minería de uso | Almacén analítico (SQLite, 1 evento/turno) | Confusión por tema, precisión por tema, recomendaciones | Agente analista + reporte autónomo en Drive (MCP) |

## Metodología

1. **Ingesta del corpus público**: descarga de los dos cursos (GitHub, Apache-2.0), limpieza de MDX/HTML y
   orden curricular desde `_toctree.yml`; extracción de las 172 preguntas de *quiz* con sus explicaciones.
2. **Chunking consciente de la estructura**: división por encabezados con empaquetado de párrafos
   (1.478 chunks de 173 lecciones) que nunca parte un bloque de código; embeddings locales
   multilingües (e5-small) e índice vectorial Chroma con similitud coseno.
3. **Grafo de agentes con reglas deterministas**: cada turno pasa por el supervisor (enrutador LLM) y un
   especialista (tutor, examen, recomendación, fuera de tema), y siempre termina en un analista que
   registra el evento y un reportero que decide si actualizar el reporte del docente en Drive.
   Las reglas de negocio son deterministas: un examen pendiente siempre se califica, y dos señales de
   confusión consecutivas disparan la recomendación de material previo.
4. **Interacción solo en español** (los estudiantes hablan español, el corpus está en inglés): los
   prompts piden respuestas en español, la frase interna `topic` del router se mantiene en inglés para
   que la recuperación semántica no pierda calidad, y las preguntas de examen se traducen al español al
   presentarlas; las explicaciones del *quiz* se mantienen en inglés, etiquetadas como tal.
5. **Evaluación experimental en dos familias**: recuperación *offline* (sin LLM, 172 consultas) y cuatro
   evals con LLM contra datasets *gold*, con juez independiente del modelo bajo test. Cada corrida escribe
   resultados por caso para el análisis de errores.

## Resultados en las evaluaciones

| Evaluación | Métrica | Resultado | Mejor configuración / nota |
| :--- | :--- | :-: | :--- |
| Recuperación (embeddings) | hit@5 / MRR@5 | **0.808 / 0.703** | e5-small gana a MiniLM (0.709/0.644); 172 consultas |
| Router del supervisor (16 casos) | accuracy | **1.000** | Dataset v1 favorable; no extrapolar |
| Mapper de respuestas de examen (7 casos) | accuracy estricta | **1.000** | Letras, multi-letra y texto libre dudoso |
| Detección de atasco (3 transcripts) | recall / falsos positivos | 0.500 / **0.000** | La regla de 2 confusiones *consecutivas* pierde 1 caso (ver Limitaciones) |
| Calidad socrática (juez LLM, 5 casos) | rúbrica media / *faithfulness* | 3.4/5 / **1.000** | Citas 100% reales; 1/5 entregó la respuesta directa |

Modelos comparados en la recuperación: `intfloat/multilingual-e5-small` (elegido, 0.808 hit@5) frente a
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (0.709). El detalle completo por caso está
en [`evals/results/ANALYSIS.md`](./evals/results/ANALYSIS.md) y en los `evals/results/*.json` de cada corrida.

## Conclusiones

- La calidad de la recuperación del RAG la define el *embedding*, no el tamaño del índice: e5-small (22M de
  parámetros) superó a MiniLM en todas las métricas y es suad multilingüe, clave para consultas en español
  contra un índice en inglés.
- El diseño *determinista encima del LLM* hace el grafo confiable: el calificador de exámenes nunca
  depends del LLM para parsear letras, y las reglas de atasco explican sus decisiones (cuando fallan, el
  análisis de errores muestra exactamente por qué y qué regla cambiar).
- El juez LLM independiente es obligatorio en el propio eval socrático: juzgar a Claude con Claude infla
  las métricas por self-preference; el análisis documentó el sesgo de familia residual.
- Los hallazgos de los evals (struggle reset, respuesta directa del tutor) son mejoras accionables del
  prompt y de la regla, no defectos irrecuperables del sistema.

## Limitaciones

- **Datasets gold v1 pequeños y favorables**: 16 + 7 + 5 + 3 casos construidos a mano; el 100% del router
  y del mapper no se extrapola. Una v2 con mensajes ambiguos y distractores discriminaría mejor.
- **La regla de atasco (struggle)** almacena señales consecutivas; un turno de tutoría sin confusión en
  medio resetea el contador y pierde el atasco real (eval: 1/2 stuck no detectado). Mejora propuesta:
  decay del contador en vez de reset.
- **El tutor a veces entrega la respuesta directa** en preguntas de definición simple (1/5 casos),
  contraviniendo la instrucción socrática. Mejora propuesta: reforzar el prompt con una contrapregunta
  obligatoria antes de cualquier revelación.
- **Relevancia a nivel de unidad** en el eval de recuperación (cota inferior): un chunk correcto de otra
  unidad cuenta como falla aparente.
- **El reporte en Drive requiere OAuth humano** (aciente del docente): el token vence (~1 h) y la política
  de Google exige que la configuración la haga la persona, no el agente.

## Ejecución

Requiere Python 3.12 y [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run hf-tutor ingest          # descarga los cursos y construye el índice local (sin API key)
uv run hf-tutor chat            # chat en consola
uv run hf-tutor app             # Streamlit: chat del estudiante
hf-tutor eval retrieval         # evaluación de recuperación (offline, sin API key)
hf-tutor eval router|mapper|stuck|socratic   # evals con LLM (datasets gold en evals/datasets/)
```

Las variables de entorno (proveedor LLM, claves, directorio de datos, Drive) están documentadas en la
[tabla del README técnico](./README-dev.md) y se configuran en un `.env` en la raíz; el notebook está
pensado para Google Colab o para ejecutar en local tras `uv sync`.

## Referencias

- Hugging Face Agents Course: <https://huggingface.co/learn/agents-course>.
- Hugging Face LLM Course: <https://huggingface.co/learn/llm-course>.
- LangGraph: <https://langchain-ai.github.io/langgraph/>.
- Google Workspace MCP servers: <https://developers.google.com/workspace/drive/api/guides/configure-mcp-server>.
- Streamlit (documentación de testing con AppTest): <https://docs.streamlit.io/develop/testing>.

---

Proyecto 3 del curso *Fundamentos de Procesamiento de Lenguaje Natural*, Ingeniería de Sistemas,
Universidad de Antioquia. 

<!-- Espejo legible en GitHub de notebooks/informe-tecnico.ipynb (el entregable notebook es el .ipynb) -->


# hf-tutor — Informe técnico

Proyecto 3 (Agentes de IA, parte 2) — Universidad de Antioquia.
Tutor **RAG multiagente** (LangGraph) sobre los cursos *Hugging Face Agents* y *NLP/LLM* (Apache-2.0).
Un estudiante conversa en español: preguntas socráticas, simulacros de examen, recomendación de material previo
cuando se atasca, e insights para el docente extraídos por un agente analista que además **publica el reporte
en Google Drive por decisión autónoma del agente** (server MCP remoto de Drive).

Este notebook es el informe exigido por la consigna; el desarrollo vive en el paquete
[`src/hf_tutor/`](../src/hf_tutor) (arquitectura en el [README](../README.md#arquitectura)) y aquí se **importa
y se muestra en ejecución**, nunca se re-implementa.

## Índice
1. [Arquitectura y decisiones](#arquitectura)
2. [Pipeline de ingesta y búsqueda](#ingesta)
3. [Turno completo del grafo (offline, con fakes)](#turno)
4. [Turno real contra Claude Sonnet (live)](#live)
5. [Evaluaciones](#evals) (retrieval + 4 evals LLM, análisis de errores reales)
6. [Limitaciones éticas, técnicas y de seguridad](#limitaciones)

## 1. Arquitectura y decisiones

Cada turno de conversación es una pasada completa por el grafo (la conversación persiste en el checkpointer,
NO en el grafo): supervisor (enrutador LLM) → un especialista → análisis analista → reportero → end, con
reglas deterministas por encima del LLM (respuestas de examen pendientes se enrutan siempre a la revisión;
confusión detectada por el supervisor en ≥2 turnos *consecutivos* envía materia) — este archivo de diseño está
en [docs/graph-diagram.png](../docs/graph-diagram.png).

Decisiones grandes (y su por qué): LangGraph en vez de smolagents (el profesor lo aprobó: el enrutamiento
determinista con runtime explicativo); los modelos abiertos en OpenRouter satisfacen la consigna y Claude
es el proveedor por defecto en desarrollo local (intercambiables a través de la dependencia con una sola
rama de make_llm); embeddings locales e5 (multilingües, para consultas en español contra un índice en inglés)
porque el corpus es en inglés y la interacción es solo-en-español (S11): la frase interna `topic` del
sinónimo del router queda en inglés por diseño para que la recuperación no pierda calidad.

```python
# El diagrama del grafo real, generado desde el paquete (no dibujado a mano):
from pathlib import Path
from IPython.display import Image, display
display(Image(filename=Path('../docs/graph-diagram.png')))
```

![grafo](docs/graph-diagram.png)

## 2. Pipeline de ingesta y búsqueda

Fuentes: `hf_tutor.corpus.sources.COURSES` (2 cursos públicos con orden de snippets en `_toctree.yml`),
limpieza de MDX/HTML en `mdx.py`, chunking consciente de números de líneas con reglas de perspectiva en
`chunking.py` (un bloque de código nunca se separa), embedding multilingüe e5 en `embeddings.py`,
índice vectorial de Chroma en `index.py`. Resultado real de la última ingestión: **1.478 chunks de 173 páginas**
+ **172 preguntas de prueba** (gold para los exámenes y el eval de recuperación).

La recuperación se muestra abajo sobre consultas en español contra el índice en inglés (e5, con customer internos
query:/passage:) — la decisión que hace posible la interacción solo-en-español del S11.

```python
from hf_tutor.config import load_settings
from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder
from hf_tutor.corpus.index import CourseIndex

settings_local = _PROJECT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
load_settings(env_file=None, require_api_key=False).replace(data_dir=_PROJECT / "data") if False else None
# data_dir RELATIVO del paquete: el índice real (1.478 chunks); la celda corre en notebooks/ con cwd fijo
from hf_tutor.config import Settings
settings_local = Settings(
    openrouter_api_key="", embedding_model=load_settings(env_file=None, require_api_key=False).embedding_model,
    data_dir=_PROJECT / "data",
)
index = CourseIndex(settings_local.chroma_dir, SentenceTransformerEmbedder(settings_local.embedding_model))
print(f"chunks en el índice: {index.count()}")
for hit in index.search("¿Qué es la atención en un Transformer?", k=2):
    print(f"{hit.score:.3f} | {hit.chunk.course}:{hit.chunk.local} | {hit.chunk.section_title}")
    print("", hit.chunk.text[:180].replace(chr(10), ' '), "…\n")
```

```
chunks en el índice: 1478

```

```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

```

```
0.852 | llm-course:chapter1/6 | Transformer Architectures
 ## Attention mechanisms  Most transformer models use full attention in the sense that the attention matrix is square. It can be a big computational bottleneck when you have long te …

0.841 | llm-course:chapter1/6 | Transformer Architectures
 ### LSH attention  [Reformer](https://huggingface.co/docs/transformers/model_doc/reformer) uses LSH attention. In the softmax(QK^t), only the biggest elements (in the softmax dimen …


```

### 3.b El turno offline ya corre en la suite

El flujo completo offline (router fakes + tutor + exam en dos turnos con regla de atasco determinística)
corre en **7 tests del grafo** con fakes deterministas, y corre *por diseño* con el mismo contrato de
interfaces que el grafo real — ver `tests/agents/test_graph.py::test_exam_ask_presents_the_nearest_gold_question`
y compañeros. Mantenerlo en la suite es más valioso que reproducirlo aquí manualmente: cada commit lo
re-ejecuta. En §4 el mismo turno completo corre live contra claude-sonnet-5-5
(`tests/agents/test_live.py`).

## 3. Turno completo del grafo (offline, con fakes de LLM)

Todo el flujo del grafo corre localmente sin red con fakes (`tests/fakes.py`); aquí reproducimos el turno
con router → tutor → analista → reportero para que se vea el estado por nodo. Ejecuto un turno de Evaluación
un caso con resultado simétrico e investigación determinista correspondiente (fallar una prueba engorda
`struggle` y termina la recomendación en el turno 2 confuso).

## 4. Turno real contra Claude Sonnet (live)

Demostración del mismo turno con el proveedor real, claude-sonnet-5-5 via Anthropic (HF_TUTOR_PROVIDER),
ejecutado como `tests/agents/test_live.py::test_one_real_turn_through_the_configured_provider`
(`uv run pytest -m live`, ~18 s). Fragmento real capturado (Día 2026-11-27):

> pregunta: "What is a tokenizer and why does it matter?" → tutor responde **en español**, socrático:
> primero da un marco breve y le pregunta al estudiante sobre tamaño de vocabulario y la relación
> dog/dogs, cita la URL de la lección y deja el contenido citado del curso en inglés (límite S11).

En esta entrega los evals ya mostraron el hallazgo inverso interesante, ver [§5](#evals).

## 5. Evaluaciones

Dos familias:

1. **Recuperación (offline, sin LLM)** — las 172 preguntas de prueba como consultas, relevancia a unidad;
   en el documento JSON se usa `hit@k`/`MRR` por corte y por curso. **e5-small gana** en todas las métricas
   (hit@1 0.640, hit@5 0.808, MRR@5 0.703; sobre paraphrase-multilingual-MiniLM 0.605/0.709/0.644).
   Pipeline real, salie puntos más abajo.
2. **Evals con LLM** (`hf-tutor eval router|mapper|socratic|stuck`) — datasets gold en `evals/datasets/`,
   juez independiente (claude-haiku-5-5; gratuita la decisión sobre la reflexión de parentesco Anthropic
   de fondo en `ANALYSIS.md`) y salida json/csv por caso.

```python
import json
from pathlib import Path
rev = next(iter(sorted(Path('../evals/results').glob('retrieval-*.json'))), None) or next(iter(sorted(Path('evals/results').glob('retrieval-*.json'))))
print(f"{rev.name}:", json.dumps(json.loads(rev.read_text())['metrics']['overall'], indent=1))
```

```
retrieval-intfloat-multilingual-e5-small.json: {
 "queries": 172,
 "at_k": {
  "1": {
   "hit": 0.6395348837209303,
   "mrr": 0.6395348837209303,
   "precision": 0.6395348837209303,
   "zero_hit_queries": 62
  },
  "3": {
   "hit": 0.7674418604651163,
   "mrr": 0.6947674418604651,
   "precision": 0.627906976744186,
   "zero_hit_queries": 40
  },
  "5": {
   "hit": 0.8081395348837209,
   "mrr": 0.7031976744186047,
   "precision": 0.5930232558139535,
   "zero_hit_queries": 33
  }
 }
}

```

### Resultados de los evals LLM (claude-sonnet-5-5 bajo test, 2026-11-29)

| eval | resultado clave | hallazgo principal |
|---|---|---|
| router (16 casos) | accuracy **1.000** | perfecto en el dataset v1 (fácil — no extrapolar) |
| mapper (7 casos) | accuracy **1.000**, letter_recall **1.0** | letras, multi-letra, texto libre dudoso |
| stuck (3 transcripts) | recall **0.500**, falsos+ **0.000** | **k1 falso negativo**: reset del `struggle` borra señales entre turnos |
| socratic (5 casos, judge haiku) | mean **3.4/5**, faithfulness **1.000** | **s5 entrega la respuesta directa** (1/5 viola la socracia); citas 100% reales |

Análisis completo de errores en [evals/results/ANALYSIS.md](../evals/results/ANALYSIS.md). Los dos
hallazgos accionables: (1) la regla `struggle` exige 2 confusiones consecutivas y un turno limpio en medio
borra el contador — candidato decaimiento; (2) el prompt socrático no impide la entrega directa ante
preguntas simples — candidato de reescritura y verificación con el juez al ejecutar los otros
evals LLM con OpenRouter si alguien quiere repetirlo.

## 6. Limitaciones éticas, técnicas y de seguridad

**Éticas**: el corpus es 100% de un curso abierto en inglés; toda la interacción es en español (público de
habla hispana). Botón S11: la entrevista del docente con datos personales mínimos (ID del estudiante, texto
del turno), procedente del panel docente para suficiente soporte académico; token de Drive del docente
nunca en el código; el UX de reportes de Drive muestra una vista del docente, no del estudiante, es material
de investigación con la única autorización del docente.

**Técnicas**: el corpus es 100% opener en inglés; sin traduccion. La relevancia actual es de unidad —
una recuperación de fragmento correcto puede diferir en parte; hit@l k es esperable solo a nivel de unidad.
El retrieval actual no rastrea embedding drift si el corpus cambia (el driver del curso más primitivo es
una ruta; si cambia un stock, hay que regenerar). El dataset v1 de los evals con LLM es pequeño y fácil:
no generaliza; en la línea, robustez ante frases ambiguas del estudiante y según qué palabras claves esperan
los casos router v2 y transcripts stuck v2.

**Seguridad**: el token de Drive del tutor ES una credencial de acceso: via live-process (tools/drive_token.py)
o live-credential (`HF_TUTOR_DRIVE_TOKEN`) y expira ~1h; el .env git-flush (nunca en el repo). El prompt
injection indirecta vía contenido de curso (documentación de referencia) es conocida de los MCP: una fuente
mixta que provee chunks Curso+ToolCalls espera el docente no Google-style y son solo casos tu-cuenta propia;
la protección del servidor real de Google MCP Drive vía form elicitation en write actions es lo que limita
el radio del fallo a solo un archivo esperado de reporte si la política está bien parada contra form elicitation.

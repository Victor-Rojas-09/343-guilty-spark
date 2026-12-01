# 343 Guilty Spark

Asistente conversacional basado el personaje de halo *343 Guilty Spark*, utilizando un sistema RAG que consulta un corpus documental sobre la historia, identidad y diálogos. Donde el fin es simular su personalidad y perspectiva para responder sobre el universo de Halo.

## Requisitos

- Docker con Docker Compose.
- [Ollama](https://ollama.com/) instalado en el equipo.
- Una clave de Google Gemini: se usa para generar los embeddings, incluso cuando el modelo de conversación es Ollama.

## Ejecutar el proyecto

### 1. Configurar las variables

Crea `.env` a partir de la plantilla para Ollama:

```bash
cp .env.ollama.example .env
```

En Windows PowerShell:

```powershell
Copy-Item .env.ollama.example .env
```

Abre `.env` y configura `GEMINI_API_KEY`. Puedes cambiar `OLLAMA_MODEL` si deseas utilizar otro modelo instalado.

### 2. Preparar Ollama

Ejecuta Ollama en el equipo y descarga el modelo configurado:

```bash
ollama serve
ollama pull gemma4:12b
```

Si Ollama ya está ejecutándose como servicio, no es necesario iniciar `ollama serve` otra vez.

### 3. Levantar los contenedores

```bash
docker compose -f docker-compose.ollama.yml up -d --build
```

Comprueba que los servicios estén activos:

```bash
docker compose -f docker-compose.ollama.yml ps
```

### 4. Ingerir los documentos

```bash
docker compose -f docker-compose.ollama.yml exec api python scripts/ingest.py
```

El proceso recorre `data/` y sus subcarpetas, e ingiere archivos PDF, Markdown y TXT. Cuando agregues o modifiques documentos, ejecuta de nuevo este comando. Los archivos sin cambios se omiten automáticamente.

### 5. Usar y verificar el asistente

Abre **http://localhost:8000** en el navegador. Para comprobar el estado del backend, visita **http://localhost:8000/health**.

Para inspeccionar los fragmentos que recupera pgvector desde la terminal:

```bash
docker compose -f docker-compose.ollama.yml exec api python scripts/test_search.py "¿Qué relación existe entre Chakas y 343 Guilty Spark?" --top-k 5
```

Para detener los contenedores sin borrar los datos almacenados:

```bash
docker compose -f docker-compose.ollama.yml down
```

## Arquitectura y funcionamiento

```text
.
├── .gitignore
├── .env.example              # API externa 
├── .env.ollama.example       # Ollama local
├── Dockerfile
├── docker-compose.yml         # API externa
├── docker-compose.ollama.yml  # Ollama local
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── docker/
│   └── init/
│       └── 01-extensions.sql
├── data/                     # Corpus documental
│   ├── community/
│   ├── dialogs/
│   ├── history/
│   ├── IMG/
│   │   └── 343_guilty_spark.png
│   └── sources/
├── docs/                     # Documentos de apoyo
├── frontend/                 
│   ├── index.html
│   ├── css/
│   │   └── styles.css
│   └── js/
│       ├── api.js            
│       ├── app.js            
│       ├── avatar.js         
│       └── audio.js          
├── scripts/
│   ├── ingest.py
│   ├── test_search.py
│   └── evaluate.py
├── reports/
│   └── eval/                 
├── src/
│   └── spark_rag/
│       ├── __init__.py
│       ├── config.py
│       ├── db/
│       │   ├── __init__.py
│       │   ├── connection.py
│       │   ├── models.py
│       │   └── sessions.py
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── loaders.py
│       │   ├── cleaner.py
│       │   ├── metadata.py
│       │   ├── embeddings.py
│       │   └── pipeline.py
│       ├── api/
│       │   ├── __init__.py
│       │   ├── main.py
│       │   ├── chat.py
│       │   └── schemas.py
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── retriever.py
│       │   ├── sources.py
│       │   ├── prompts.py
│       │   ├── llm.py
│       │   ├── llm_errors.py
│       │   ├── structured.py
│       │   ├── fallback.py
│       │   ├── chain.py
│       │   ├── mood.py
│       │   ├── history.py
│       │   ├── service.py
│       │   ├── errors.py
│       │   └── evaluation.py
│       └── tts/
│           └── __init__.py
└── tests/
    ├── unit/
    ├── integration/
    └── eval/
        └── spark_questions.json
```

| Componente | Función |
| --- | --- |
| `src/spark_rag/ingestion/` | Lee documentos, limpia el texto, crea fragmentos, añade metadatos y genera embeddings. |
| `src/spark_rag/db/` | Conecta con PostgreSQL/pgvector y almacena el control de ingesta y las sesiones. |
| `src/spark_rag/rag/` | Recupera evidencia, aplica las reglas de personalidad, construye el prompt y consulta el modelo de chat. |
| `src/spark_rag/api/` | Expone el chat mediante FastAPI y sirve la interfaz web. |
| `frontend/` | Interfaz conversacional, Monitor visual, historial y referencias de las fuentes recuperadas. |
| `scripts/` | Comandos para ingerir documentos, probar búsquedas y ejecutar evaluaciones. |

### Parámetros principales

- **Fragmentación:** 1.000 caracteres por fragmento y 150 caracteres de solapamiento, por defecto.
- **Embeddings:** `gemini-embedding-001`, con dimensión 768.
- **Búsqueda:** hasta 5 fragmentos (`top-k`), con similitud mínima de 0,68.
- **Índice vectorial:** HNSW con operadores de distancia coseno.
- **Fuentes:** la carpeta clasifica los fragmentos como historia/canon, diálogos/transcripciones, referencias o comunidad. La comunidad se trata como interpretación, no como canon.

Estos valores se pueden modificar desde `.env`. La dimensión de los embeddings debe coincidir con la dimensión configurada en la colección vectorial.

### Sistema de Langchain

El `SYSTEM_PROMPT` de `src/spark_rag/rag/prompts.py` establece la identidad, cronología, tono y reglas de evidencia de Spark. En cada consulta se añade la pregunta, el historial reciente de la sesión y los fragmentos recuperados. Si no hay evidencia pertinente, el prompt indica que debe reconocer esa limitación sin salir del personaje.

Las conversaciones se guardan en PostgreSQL y se recupera un historial limitado por sesión. Esto conserva el hilo de la conversación, pero no significa que el modelo haya sido reentrenado ni que disponga de todos los documentos en cada respuesta.

## Nota sobre los proveedores

La configuración anterior usa **Ollama para generar las respuestas** y **Gemini para los embeddings**. También se puede usar Gemini como modelo de chat: crea `.env` desde `.env.example` y levanta los servicios con `docker compose up -d --build`. Si no configuras una clave del proveedor de respaldo NVIDIA, deja `LLM_FALLBACK_PROVIDERS=` vacío en `.env`.

El campo `audio_url` actualmente es `null`; el proyecto no genera voz.

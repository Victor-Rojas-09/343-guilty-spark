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
│       │   ├── audio.py
│       │   ├── security.py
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
│           ├── __init__.py
│           ├── base.py
│           ├── edge.py
│           ├── manager.py
│           └── service.py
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
| `src/spark_rag/tts/` | Sintetiza voz (Edge TTS por defecto), gestiona archivos temporales con TTL y valida su entrega. Aislado del RAG. |
| `src/spark_rag/api/` | Expone el chat (JSON y SSE), el audio TTS y sirve la interfaz web. |
| `frontend/` | Interfaz conversacional, Monitor reactivo al audio, historial y referencias de las fuentes recuperadas. |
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

---

## Voz / TTS (Etapa 4)

El proyecto puede sintetizar la respuesta a voz y reproducirla en el navegador con animaciones reactivas. La voz es **opcional y tolerante a fallos**: si está desactivada, el proveedor falla o expira el tiempo, el chat de texto continúa y `audio_url` es `null`.

- **Proveedor por defecto:** [`edge-tts`](https://github.com/rany2/edge-tts) (gratuito, sin clave; requiere salida a Internet).
- **Arquitectura:** `src/spark_rag/tts/` con una interfaz `TTSProvider`, la implementación `EdgeTTSProvider`, un `AudioFileManager` (archivos UUID + limpieza por TTL) y un `TTSService` que orquesta todo. No está acoplado al RAG.
- **Activación:** `TTS_ENABLED=true`. Si es `false`, nunca se genera audio.
- **Entrega:** `GET /api/audio/{filename}` valida que el nombre sea un UUIDv4 + `.mp3` (anti path traversal) y solo sirve archivos del directorio controlado.
- **Frontend:** `frontend/js/audio.js` usa la Web Audio API (`AudioContext` + `AnalyserNode`) para reproducir, pausar y exponer el volumen en tiempo real; `frontend/js/avatar.js` sincroniza el brillo/pulso del Monitor con ese volumen vía `requestAnimationFrame`. El botón **Voz ON/OFF** (persistido en `localStorage`) activa o desactiva el audio por sesión.

Variables principales:

| Variable | Por defecto | Descripción |
| --- | --- | --- |
| `TTS_ENABLED` | `false` | Interruptor maestro de la voz. |
| `TTS_PROVIDER` | `edge` | Proveedor de TTS (`edge`). |
| `TTS_VOICE` | `en-GB-RyanNeural` | Voz de Edge TTS. |
| `TTS_TIMEOUT_SECONDS` | `15` | Tiempo máximo de síntesis antes de devolver `audio_url: null`. |
| `TTS_OUTPUT_DIR` | `/tmp/spark_tts` | Directorio de audio temporal (en Docker es un `tmpfs`). |
| `TTS_TTL_SECONDS` | `600` | Antigüedad máxima de un archivo antes de borrarse. |

## Streaming SSE (Etapa 4)

Además de `POST /api/chat` (retrocompatible, respuesta completa), existe `POST /api/chat/stream`, que emite Server-Sent Events:

- `start`: inicio del turno (`session_id` si ya existe).
- `chunk`: fragmentos del texto conforme se revelan.
- `audio`: (opcional) `audio_url` cuando hay voz disponible.
- `done`: payload final con `reply`, `mood`, `sources`, `audio_url`, `session_id` y `source_details`.
- `error`: mensaje controlado (`{error, detail}`) si algo falla.

El frontend usa el streaming por defecto (`frontend/js/api.js` → `sendChatStream`) y cae automáticamente a `/api/chat` si el stream falla. El texto se renderiza con `textContent` (nunca `innerHTML`), por lo que es seguro frente a inyección.

> Nota de diseño: como el modelo devuelve salida estructurada `{reply, mood}` (JSON), los `chunk` se emiten tras generar la respuesta completa, dividiendo el `reply` en fragmentos para una experiencia progresiva fluida. El contrato de `done` es idéntico al de `/api/chat`.

## Seguridad y operación

- **CORS restringido:** `CORS_ORIGINS` (CSV) define los orígenes permitidos. Por defecto `http://localhost:8000`; **no** se usa `*`. En producción indica tu dominio real (p. ej. `https://spark.midominio.com`).
- **Rate limiting:** `RATE_LIMIT_PER_MINUTE` (por defecto `30`) limita las peticiones por IP a `/api/chat` y `/api/chat/stream` con una ventana deslizante en memoria (respuesta `429` con `Retry-After`). Es adecuado para instancia única; para varios workers usa un limitador distribuido (p. ej. Redis).
- **Sin secretos en logs ni respuestas:** los errores se sanean con `describe_error()` (enmascara `AIza…`, `nvapi-…`, `sk-…`, `Bearer …`, `password=…`, URLs con credenciales). Las respuestas de error solo contienen `{error, detail}` controlados.
- **Archivos de audio:** nombres UUIDv4 validados con regex + resolución bajo el directorio base (anti path traversal); expiran por TTL.
- **Despliegue seguro:** no expongas PostgreSQL fuera de la red interna de Compose; mantén `TTS_ENABLED=false` si no necesitas voz; sirve la API detrás de TLS; define `CORS_ORIGINS` con tus dominios; revisa que `.env` nunca se versione (ya está en `.gitignore`).

### Variables de entorno añadidas en la Etapa 4

```dotenv
# CORS (CSV de orígenes; "*" solo en desarrollo)
CORS_ORIGINS=http://localhost:8000
# Rate limiting por IP en /api/chat
RATE_LIMIT_PER_MINUTE=30

# TTS / Voz
TTS_ENABLED=false
TTS_PROVIDER=edge
TTS_VOICE=en-GB-RyanNeural
TTS_TIMEOUT_SECONDS=15
TTS_OUTPUT_DIR=/tmp/spark_tts
TTS_TTL_SECONDS=600
```

### Probar la Etapa 4 localmente

1. **Tests (sin servicios externos):**

   ```bash
   pip install -r requirements-dev.txt
   pytest            # 463 pasan; las de integración se omiten sin RUN_INTEGRATION=1
   ```

2. **Activar la voz** (edita `.env`):

   ```dotenv
   TTS_ENABLED=true
   ```

3. **Levantar y probar en el navegador:** abre `http://localhost:8000`, alterna **Voz ON**, envía un mensaje y observa cómo el Monitor pulsa con el audio. El botón **⏸ Pausar** aparece durante la reproducción.

4. **Probar el streaming desde la terminal:**

   ```bash
   curl -N -X POST http://localhost:8000/api/chat/stream \
     -H "Content-Type: application/json" \
     -d '{"message": "¿Quién era Chakas?", "generate_audio": false}'
   ```

   Verás eventos `start`, `chunk`, `done` (o `error`).

5. **Verificar la entrega de audio:** con `TTS_ENABLED=true`, la respuesta incluye `audio_url` (p. ej. `/api/audio/<uuid>.mp3`); ábrelo en el navegador o con `curl`.


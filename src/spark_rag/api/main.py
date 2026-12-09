from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from spark_rag import __version__
from spark_rag.api.audio import router as audio_router
from spark_rag.api.chat import router as chat_router
from spark_rag.api.security import RateLimitExceeded
from spark_rag.config import get_settings
from spark_rag.db.connection import check_database
from spark_rag.rag.errors import (
    LLMConfigurationError,
    LLMUnavailable,
    RetrievalUnavailable,
    SessionNotFound,
    SparkError,
    StorageUnavailable,
)

logger = logging.getLogger(__name__)

_ERROR_MAP: dict[type[SparkError], tuple[int, str, str]] = {
    SessionNotFound: (
        404,
        "session_not_found",
        "La sesión indicada no existe. Inicia una conversación sin session_id.",
    ),
    LLMConfigurationError: (
        503,
        "llm_not_configured",
        "El modelo de conversación no está configurado.",
    ),
    LLMUnavailable: (
        503,
        "llm_unavailable",
        "El modelo de conversación no está disponible. Inténtalo más tarde.",
    ),
    RetrievalUnavailable: (
        503,
        "retrieval_unavailable",
        "La memoria documental no está disponible. Inténtalo más tarde.",
    ),
    StorageUnavailable: (
        503,
        "storage_unavailable",
        "El historial de conversación no está disponible. Inténtalo más tarde.",
    ),
}


def _error(status_code: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"error": error, "detail": detail}
    )


def _resolve_frontend_dir() -> Path | None:
    settings = get_settings()
    project_root = settings.resolve_data_dir().parent
    frontend_dir = project_root / "frontend"
    if frontend_dir.is_dir() and (frontend_dir / "index.html").is_file():
        return frontend_dir
    docker_frontend = Path("/app/frontend")
    if docker_frontend.is_dir() and (docker_frontend / "index.html").is_file():
        return docker_frontend
    return None


def _resolve_asset_path(filename: str) -> Path | None:
    settings = get_settings()
    data_dir = settings.resolve_data_dir()
    candidates = [
        data_dir / "IMG" / filename,
        data_dir / "sources" / filename,
        Path("/app/data/IMG") / filename,
        Path("/app/data/sources") / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _check_ollama_connectivity() -> dict[str, object]:
    settings = get_settings()
    if settings.llm_provider != "ollama":
        return {"reachable": None, "models_available": []}
    import json as _json
    import urllib.request

    base = settings.ollama_base_url.rstrip("/")
    result: dict[str, object] = {"reachable": False, "models_available": []}
    try:
        req = urllib.request.Request(f"{base}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = _json.loads(resp.read().decode())
        result["reachable"] = True
        models = data.get("models", []) if isinstance(data, dict) else []
        result["models_available"] = [
            m.get("name", "") for m in models if isinstance(m, dict)
        ]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ollama no responde en %s: %s", base, exc)
    return result


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        from spark_rag.db.sessions import PostgresSessionStore

        PostgresSessionStore().initialize()
    except Exception as exc:  # noqa: BLE001
        logger.warning("No se pudo preparar el esquema de sesiones: %s", exc)
    check_chat_configuration()
    ollama_status = _check_ollama_connectivity()
    if ollama_status["reachable"] is False:
        logger.warning(
            "Ollama no está accesible. Si LLM_PROVIDER=ollama, /api/chat "
            "fallará hasta que Ollama responda en %s.",
            get_settings().ollama_base_url,
        )
    yield


def check_chat_configuration() -> None:
    try:
        from spark_rag.rag.fallback import chat_configuration_problem

        problem = chat_configuration_problem()
    except Exception as exc:  # noqa: BLE001
        logger.warning("No se pudo comprobar la configuración del chat: %s", exc)
        return
    if problem:
        logger.error("Chat sin configurar: %s", problem)


app = FastAPI(
    title="343 Guilty Spark // RAG",
    version=__version__,
    description="Asistente RAG: salud, chat, TTS, SSE y frontend (Etapa 4).",
    lifespan=lifespan,
)

_cors_origins = [
    origin.strip()
    for origin in get_settings().cors_origins.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SparkError)
async def spark_error_handler(_: Request, exc: SparkError) -> JSONResponse:
    status_code, error, detail = _ERROR_MAP.get(
        type(exc), (503, "service_unavailable", "Servicio no disponible.")
    )
    return _error(status_code, error, detail)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_error_handler(_: Request, exc: RateLimitExceeded) -> JSONResponse:
    return exc.response


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    problems: list[str] = []
    for item in exc.errors():
        location = ".".join(str(part) for part in item.get("loc", ()) if part != "body")
        message = str(item.get("msg", "valor inválido")).removeprefix("Value error, ")
        problems.append(f"{location}: {message}" if location else message)
    detail = "; ".join(problems) or "Solicitud inválida."
    return _error(422, "invalid_request", detail)


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Error no controlado: %s", type(exc).__name__)
    return _error(500, "internal_error", "Error interno del servidor.")


def _active_llm_info() -> dict[str, object]:
    from spark_rag.rag.llm import chat_model_name

    settings = get_settings()
    provider = settings.llm_provider
    info: dict[str, object] = {
        "llm_provider": provider,
        "llm_model": chat_model_name(settings, provider),
    }
    fallback = settings.llm_fallback_provider_list
    if fallback:
        info["llm_fallback"] = [chat_model_name(settings, p) for p in fallback]
    if provider == "ollama":
        info["ollama_base_url"] = settings.ollama_base_url
        info["ollama_model"] = settings.ollama_model
    return info


app.include_router(chat_router)
app.include_router(audio_router)


@app.get("/health")
def health() -> JSONResponse:
    status = check_database()
    llm_info = _active_llm_info()
    payload: dict[str, object] = {
        "status": "ok" if status.ok else "degraded",
        "service": "spark-rag",
        "version": __version__,
        "database": status.error is None or status.server_version is not None,
        "pgvector": status.pgvector_version is not None,
        "pgvector_version": status.pgvector_version,
        **llm_info,
    }
    if status.error and status.pgvector_version is None:
        payload["detail"] = status.error
    return JSONResponse(
        content=payload,
        status_code=200 if status.ok else 503,
    )


_avatar_path = _resolve_asset_path("343_guilty_spark.png")
_background_path = _resolve_asset_path("Instalaciones_04.png")


def _serve_asset(path: Path | None, detail: str) -> FileResponse | JSONResponse:
    if path is None or not path.is_file():
        return JSONResponse(
            status_code=404,
            content={"error": "asset_not_found", "detail": detail},
        )
    return FileResponse(
        path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/assets/343_guilty_spark.png", response_model=None)
def serve_avatar() -> FileResponse | JSONResponse:
    return _serve_asset(_avatar_path, "Imagen del Monitor no disponible.")


@app.get("/assets/Instalaciones_04.png", response_model=None)
def serve_background() -> FileResponse | JSONResponse:
    return _serve_asset(
        _background_path, "Imagen de la instalación no disponible."
    )


_frontend_dir = _resolve_frontend_dir()
if _frontend_dir is not None:
    app.mount(
        "/", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend"
    )
else:
    logger.info("Frontend no encontrado; no se sirven archivos estáticos.")

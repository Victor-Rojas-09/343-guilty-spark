from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from spark_rag.api.schemas import ChatRequest, ChatResponse, ErrorResponse, SourceDetail
from spark_rag.api.security import check_rate_limit
from spark_rag.rag.errors import (
    LLMConfigurationError,
    RetrievalUnavailable,
    SparkError,
    describe_error,
)
from spark_rag.rag.service import ChatService, get_chat_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])

# Mapa de errores para eventos SSE (mismo que _ERROR_MAP en main.py).
_SSE_ERROR_MAP: dict[type[SparkError], tuple[str, str]] = {
    "SessionNotFound": (
        "session_not_found",
        "La sesión indicada no existe. Inicia una conversación sin session_id.",
    ),
    "LLMConfigurationError": (
        "llm_not_configured",
        "El modelo de conversación no está configurado.",
    ),
    "LLMUnavailable": (
        "llm_unavailable",
        "El modelo de conversación no está disponible. Inténtalo más tarde.",
    ),
    "RetrievalUnavailable": (
        "retrieval_unavailable",
        "La memoria documental no está disponible. Inténtalo más tarde.",
    ),
    "StorageUnavailable": (
        "storage_unavailable",
        "El historial de conversación no está disponible. Inténtalo más tarde.",
    ),
}


def get_service() -> ChatService:
    """Dependencia sustituible en pruebas mediante `app.dependency_overrides`."""
    try:
        return get_chat_service()
    except LLMConfigurationError:
        raise
    except Exception as exc:  # se traduce a error de dominio
        logger.error("No se pudo inicializar el servicio: %s", type(exc).__name__)
        raise RetrievalUnavailable("La memoria documental no está disponible.") from exc


async def _generate_audio(
    text: str, generate_audio: bool | None
) -> str | None:
    """Genera audio TTS de forma tolerante a fallos.

    Siempre devuelve ``None`` si el TTS está deshabilitado o el proveedor falla.
    Nunca lanza excepciones.
    """
    from spark_rag.tts.service import get_tts_service

    try:
        service = get_tts_service()
        return await service.synthesize(text, generate_audio)
    except Exception as exc:  # noqa: BLE001
        logger.warning("TTS no disponible: %s", type(exc).__name__)
        return None


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Sesión inexistente."},
        422: {"model": ErrorResponse, "description": "Solicitud inválida."},
        429: {"model": ErrorResponse, "description": "Demasiadas peticiones."},
        503: {"model": ErrorResponse, "description": "Dependencia no disponible."},
    },
)
async def chat(
    request: ChatRequest,
    service: Annotated[ChatService, Depends(get_service)],
    _: Annotated[None, Depends(check_rate_limit)],
) -> ChatResponse:
    """Responde en personaje usando la memoria documental y la sesión indicada."""
    result = await asyncio.to_thread(
        service.chat, request.message, request.session_id
    )

    audio_url = await _generate_audio(result.reply, request.generate_audio)

    return ChatResponse(
        reply=result.reply,
        mood=result.mood,
        sources=result.sources,
        audio_url=audio_url,
        session_id=result.session_id,
        source_details=[
            SourceDetail.model_validate(detail) for detail in result.source_details
        ],
    )


def _sse_event(event: str, data: dict | str) -> str:
    """Formatea un evento SSE."""
    payload = json.dumps(data, ensure_ascii=False) if isinstance(data, dict) else data
    return f"event: {event}\ndata: {payload}\n\n"


def _split_chunks(text: str, words_per_chunk: int = 10) -> list[str]:
    """Divide *text* en fragmentos de *words_per_chunk* palabras aproximadamente."""
    words = text.split()
    chunks: list[str] = []
    for i in range(0, len(words), words_per_chunk):
        chunk = " ".join(words[i : i + words_per_chunk])
        chunks.append(chunk)
    return chunks if chunks else [text]


@router.post(
    "/chat/stream",
    responses={
        200: {"description": "Stream SSE con eventos start, chunk, done, error."},
        422: {"model": ErrorResponse, "description": "Solicitud inválida."},
        429: {"model": ErrorResponse, "description": "Demasiadas peticiones."},
    },
)
async def chat_stream(
    request: ChatRequest,
    service: Annotated[ChatService, Depends(get_service)],
    _: Annotated[None, Depends(check_rate_limit)],
) -> StreamingResponse:
    """Responde en personaje con streaming SSE.

    Eventos:
    - ``start``: inicio del turno con session_id.
    - ``chunk``: fragmentos del texto de la respuesta.
    - ``done``: payload final completo (reply, mood, sources, audio_url, session_id).
    - ``error``: mensaje controlado si ocurre un fallo.
    """

    async def event_generator() -> AsyncGenerator[str, None]:
        session_id = request.session_id

        try:
            # ── start ──────────────────────────────────────────────
            start_data: dict = {}
            if session_id:
                start_data["session_id"] = str(session_id)
            yield _sse_event("start", start_data)

            # ── Ejecutar chat en threadpool ────────────────────────
            result = await asyncio.to_thread(
                service.chat, request.message, request.session_id
            )

            # Capturar session_id real (puede ser nueva).
            session_id = result.session_id

            # ── Generar audio ──────────────────────────────────────
            audio_url = await _generate_audio(result.reply, request.generate_audio)

            # ── audio event (antes de los chunks, para que el frontend prepare) ──
            if audio_url:
                yield _sse_event("audio", {"audio_url": audio_url})

            # ── chunks de texto ────────────────────────────────────
            chunks = _split_chunks(result.reply, words_per_chunk=10)
            for chunk_text in chunks:
                yield _sse_event("chunk", {"text": chunk_text})
                await asyncio.sleep(0.02)  # Pequeño delay para UX progresiva.

            # ── done ───────────────────────────────────────────────
            done_data = {
                "reply": result.reply,
                "mood": result.mood.value,
                "sources": result.sources,
                "audio_url": audio_url,
                "session_id": str(result.session_id),
                "source_details": [
                    SourceDetail.model_validate(detail).model_dump()
                    for detail in result.source_details
                ],
            }
            yield _sse_event("done", done_data)

        except SparkError as exc:
            error_name = type(exc).__name__
            error_code, detail = _SSE_ERROR_MAP.get(
                error_name,
                ("service_unavailable", "Servicio no disponible."),
            )
            yield _sse_event("error", {"error": error_code, "detail": detail})

        except Exception as exc:  # noqa: BLE001
            logger.error("Error en streaming: %s", describe_error(exc))
            yield _sse_event(
                "error",
                {"error": "internal_error", "detail": "Error interno del servidor."},
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )

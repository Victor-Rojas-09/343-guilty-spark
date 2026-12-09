"""Endpoint de entrega segura de archivos de audio generados por TTS.

Valida que el nombre del archivo sea un UUIDv4 + ``.mp3`` para prevenir path
traversal. Resuelve solo dentro del directorio controlado de TTS. Devuelve
404 si el archivo no existe o el nombre no es válido.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

from spark_rag.tts.manager import AUDIO_MIME_TYPE, validate_filename
from spark_rag.tts.service import get_tts_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/audio", tags=["audio"])


@router.get("/{filename}", response_model=None)
def serve_audio(filename: str) -> FileResponse | JSONResponse:
    """Sirve un archivo de audio generado por TTS.

    El *filename* debe ser un UUIDv4 seguido de ``.mp3``. Cualquier otro
    formato se rechaza con 422 para evitar path traversal.

    Si el archivo no existe (p. ej. expiró por TTL), devuelve 404.
    """
    if not validate_filename(filename):
        return JSONResponse(
            status_code=422,
            content={
                "error": "invalid_filename",
                "detail": "Nombre de archivo no válido.",
            },
        )

    manager = get_tts_service().manager
    path = manager.resolve(filename)
    if path is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "audio_not_found",
                "detail": "El archivo de audio no existe o ha expirado.",
            },
        )

    return FileResponse(
        path,
        media_type=AUDIO_MIME_TYPE,
        headers={
            "Cache-Control": "public, max-age=600",
            "X-Content-Type-Options": "nosniff",
        },
    )

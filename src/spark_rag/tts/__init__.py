"""Módulo TTS (Texto a Voz) — Etapa 4.

Aislado del motor RAG. La API de chat usa ``TTSService`` para generar audio
de forma opcional y tolerante a fallos.

Uso rápido::

    from spark_rag.tts.service import get_tts_service
    service = get_tts_service()
    url = await service.synthesize("Hola, Reclamador.")
    # url == "/api/audio/{uuid}.mp3" o None si TTS deshabilitado/falló.
"""

from spark_rag.tts.base import TTSProvider
from spark_rag.tts.manager import AudioFileManager, validate_filename
from spark_rag.tts.service import TTSService, build_tts_service, get_tts_service

__all__ = [
    "AudioFileManager",
    "TTSProvider",
    "TTSService",
    "build_tts_service",
    "get_tts_service",
    "validate_filename",
]

"""Servicio de texto a voz: orquesta proveedor + gestor de archivos (Etapa 4).

Este servicio es el único punto de contacto entre el sistema de conversación
y el módulo TTS. La API de chat llama a ``TTSService.synthesize()`` y recibe
una URL relativa al audio generado, o ``None`` si el TTS está deshabilitado,
el usuario lo rechazó, o el proveedor falló.

El servicio nunca lanza excepciones: captura todos los fallos, los registra
sin exponer secretos (usando ``describe_error()``), y devuelve ``None``.
"""

from __future__ import annotations

import asyncio
import logging
from functools import lru_cache
from pathlib import Path

from spark_rag.config import Settings, get_settings
from spark_rag.rag.errors import describe_error
from spark_rag.tts.base import TTSProvider
from spark_rag.tts.edge import EdgeTTSProvider
from spark_rag.tts.manager import AudioFileManager

logger = logging.getLogger(__name__)


class TTSService:
    """Orquesta la generación de audio a partir de texto.

    Args:
        provider: Implementación concreta de ``TTSProvider``.
        manager: Gestor de archivos temporales.
        timeout: Segundos máximos para la síntesis.
        enabled: Si ``False``, ``synthesize()`` siempre devuelve ``None``.
    """

    def __init__(
        self,
        provider: TTSProvider,
        manager: AudioFileManager,
        timeout: float = 15.0,
        enabled: bool = True,
    ) -> None:
        self._provider = provider
        self._manager = manager
        self._timeout = timeout
        self._enabled = enabled

    @property
    def manager(self) -> AudioFileManager:
        return self._manager

    async def synthesize(
        self, text: str, generate_audio: bool | None = None
    ) -> str | None:
        """Genera audio para *text* y devuelve la URL relativa (``/api/audio/{file}``).

        Args:
            text: Texto a sintetizar.
            generate_audio: Si el usuario solicitó explícitamente audio. ``None``
                usa el valor de ``enabled``.

        Returns:
            URL relativa al archivo de audio, o ``None`` si no se generó.
        """
        # `enabled` es el interruptor maestro: si el TTS está deshabilitado
        # globalmente, nunca se genera audio aunque el cliente lo solicite.
        if not self._enabled:
            return None
        should_generate = True if generate_audio is None else generate_audio
        if not should_generate:
            return None

        try:
            audio = await asyncio.wait_for(
                self._provider.synthesize(text),
                timeout=self._timeout,
            )
        except TimeoutError:
            logger.warning(
                "TTS: timeout (%.1f s) superado al sintetizar.", self._timeout
            )
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("TTS: fallo del proveedor: %s", describe_error(exc))
            return None

        if not audio:
            logger.warning("TTS: el proveedor devolvió audio vacío.")
            return None

        try:
            filename = self._manager.save(audio)
        except OSError as exc:
            logger.error("TTS: no se pudo guardar el audio: %s", describe_error(exc))
            return None

        url = f"/api/audio/{filename}"
        logger.info("TTS: audio generado correctamente (%s).", filename)
        return url


def build_tts_service(settings: Settings | None = None) -> TTSService:
    """Construye el servicio TTS desde la configuración."""
    settings = settings or get_settings()
    manager = AudioFileManager(
        output_dir=Path(settings.tts_output_dir),
        ttl_seconds=settings.tts_ttl_seconds,
    )

    provider: TTSProvider
    if settings.tts_provider == "edge":
        provider = EdgeTTSProvider(voice=settings.tts_voice)
    else:
        logger.warning(
            "Proveedor TTS '%s' no reconocido; se usa 'edge'.",
            settings.tts_provider,
        )
        provider = EdgeTTSProvider(voice=settings.tts_voice)

    return TTSService(
        provider=provider,
        manager=manager,
        timeout=settings.tts_timeout_seconds,
        enabled=settings.tts_enabled,
    )


@lru_cache
def get_tts_service() -> TTSService:
    """Instancia reutilizable del servicio TTS."""
    return build_tts_service()

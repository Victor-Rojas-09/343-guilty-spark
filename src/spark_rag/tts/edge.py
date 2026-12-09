"""Proveedor `edge-tts`: síntesis de voz via Microsoft Edge (gratuita).

Utiliza `edge-tts`, que se comunica con los endpoints de síntesis de voz de
Microsoft Edge. No requiere clave de API, por lo que es ideal como proveedor
por defecto para desarrollo y Docker.

Requiere conexión a Internet. Si no hay red o el servicio no responde,
`synthesize()` lanza `TimeoutError` o `RuntimeError`; el servicio de TTS
captura estos fallos y devuelve `audio_url: null` sin afectar al chat de
texto.
"""

from __future__ import annotations

import io
import logging

from spark_rag.tts.base import TTSProvider

logger = logging.getLogger(__name__)


class EdgeTTSProvider(TTSProvider):
    """Proveedor de texto a voz con `edge-tts`.

    Args:
        voice: Voz de Edge TTS (p. ej. ``en-GB-RyanNeural``).
        rate: Velocidad relativa del habla (p. ej. ``"+0%"``).
        pitch: Tono relativo (p. ej. ``"+0Hz"``).
    """

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
    ) -> None:
        self._voice = voice
        self._rate = rate
        self._pitch = pitch

    async def synthesize(self, text: str) -> bytes:
        """Genera MP3 a partir de *text* usando edge-tts."""
        import edge_tts  # noqa: PLC0415 — import tardío: solo si TTS habilitado

        communicate = edge_tts.Communicate(
            text=text,
            voice=self._voice,
            rate=self._rate,
            pitch=self._pitch,
        )
        buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buffer.write(chunk["data"])
        audio = buffer.getvalue()
        if not audio:
            raise RuntimeError("edge-tts no generó audio (respuesta vacía).")
        logger.debug("edge-tts generó %d bytes de audio.", len(audio))
        return audio

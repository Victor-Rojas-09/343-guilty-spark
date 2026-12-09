"""Gestor de archivos de audio temporales con expiración por TTL (Etapa 4).

Almacena los archivos de audio en un directorio controlado. Cada archivo se
identifica con un UUIDv4 + extensión ``.mp3``. La limpieza es perezosa: se
ejecuta en cada operación de guardado, eliminando archivos cuya antigüedad
supera el TTL configurado.

La validación del nombre de archivo evita path traversal: solo se aceptan
nombres que coincidan exactamente con el patrón UUID + ``.mp3``.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)

# Patrón estricto: UUIDv4 + .mp3. No permite path separators ni caracteres especiales.
_FILENAME_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.mp3$"
)

AUDIO_MIME_TYPE = "audio/mpeg"


def validate_filename(filename: str) -> bool:
    """Comprueba que *filename* es un nombre de archivo de audio válido y seguro."""
    return bool(_FILENAME_RE.match(filename))


class AudioFileManager:
    """Gestiona el almacenamiento temporal de archivos de audio generados.

    Args:
        output_dir: Directorio donde se guardan los archivos (se crea si no existe).
        ttl_seconds: Tiempo de vida de cada archivo en segundos. La limpieza es
            perezosa (en cada ``save()``).
    """

    def __init__(self, output_dir: Path, ttl_seconds: int = 600) -> None:
        self._dir = Path(output_dir)
        self._ttl = ttl_seconds
        self._dir.mkdir(parents=True, exist_ok=True)

    @property
    def output_dir(self) -> Path:
        return self._dir

    def save(self, audio: bytes) -> str:
        """Guarda *audio* en un archivo UUID.mp3 y devuelve el nombre del archivo.

        Ejecuta limpieza perezosa de archivos expirados antes de guardar.
        """
        self._cleanup_expired()
        filename = f"{uuid4()}.mp3"
        path = self._dir / filename
        path.write_bytes(audio)
        logger.debug("Audio guardado: %s (%d bytes)", filename, len(audio))
        return filename

    def resolve(self, filename: str) -> Path | None:
        """Resuelve *filename* a un ``Path`` seguro dentro del directorio controlado.

        Devuelve ``None`` si el nombre no es válido o el archivo no existe.
        """
        if not validate_filename(filename):
            return None
        path = self._dir / filename
        # Verificar que el path resuelto está bajo el directorio base (anti-traversal).
        try:
            resolved = path.resolve()
            resolved.relative_to(self._dir.resolve())
        except (ValueError, OSError):
            return None
        if not resolved.is_file():
            return None
        return resolved

    def _cleanup_expired(self) -> None:
        """Elimina archivos de audio cuya antigüedad supera el TTL."""
        now = time.time()
        removed = 0
        try:
            for path in self._dir.iterdir():
                if path.suffix != ".mp3" or not path.is_file():
                    continue
                age = now - path.stat().st_mtime
                if age > self._ttl:
                    try:
                        path.unlink()
                        removed += 1
                    except OSError:
                        logger.warning(
                            "No se pudo eliminar audio expirado: %s", path.name
                        )
        except OSError:
            pass
        if removed:
            logger.info(
                "Limpieza TTS: %d archivo(s) expirado(s) eliminado(s).", removed
            )

    def cleanup(self) -> int:
        """Fuerza limpieza de archivos expirados y devuelve cuántos se eliminaron."""
        now = time.time()
        removed = 0
        for path in self._dir.iterdir():
            if path.suffix != ".mp3" or not path.is_file():
                continue
            if (now - path.stat().st_mtime) > self._ttl:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

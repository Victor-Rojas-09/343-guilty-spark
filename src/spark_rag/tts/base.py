"""Interfaz base de proveedores de texto a voz (Etapa 4).

Cada proveedor concreto implementa `synthesize()` de forma asíncrona. El
servicio de TTS orquesta el proveedor, el gestor de archivos y la
configuración; ninguna otra parte del sistema (RAG, API) acopla con los
detalles del proveedor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TTSProvider(ABC):
    """Proveedor abstracto de texto a voz.

    `synthesize()` recibe texto plano y devuelve los bytes del audio (MP3 u
    otro formato según el proveedor). Implementaciones concretas deben ser
    tolerantes a fallos de red: el servicio orquesta timeouts y captura
    excepciones.
    """

    @abstractmethod
    async def synthesize(self, text: str) -> bytes:
        """Genera audio a partir de *text* y devuelve los bytes.

        Raises:
            TimeoutError: Si el proveedor no respondió a tiempo.
            RuntimeError: Si la generación falló por otra razón.
        """

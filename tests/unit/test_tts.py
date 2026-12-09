"""Pruebas del módulo TTS (Etapa 4) con proveedores simulados.

No requieren red ni `edge-tts`: usan un proveedor falso que devuelve bytes de
audio, falla o se cuelga para ejercitar los caminos de éxito y de error.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from spark_rag.config import Settings
from spark_rag.tts.base import TTSProvider
from spark_rag.tts.manager import AudioFileManager, validate_filename
from spark_rag.tts.service import TTSService, build_tts_service

FAKE_MP3 = b"ID3\x03\x00\x00\x00\x00\x00\x00fake-mp3-bytes"


class FakeProvider(TTSProvider):
    """Proveedor de prueba configurable."""

    def __init__(
        self,
        audio: bytes = FAKE_MP3,
        *,
        error: Exception | None = None,
        delay: float = 0.0,
        calls: list[str] | None = None,
    ) -> None:
        self.audio = audio
        self.error = error
        self.delay = delay
        self.calls = calls if calls is not None else []

    async def synthesize(self, text: str) -> bytes:
        self.calls.append(text)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.audio


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    return tmp_path / "tts"


def _service(
    provider: TTSProvider,
    output_dir: Path,
    *,
    timeout: float = 5.0,
    enabled: bool = True,
) -> TTSService:
    manager = AudioFileManager(output_dir=output_dir, ttl_seconds=600)
    return TTSService(
        provider=provider, manager=manager, timeout=timeout, enabled=enabled
    )


# ── Validación de nombres ──────────────────────────────────────────


def test_valida_uuid_mp3() -> None:
    assert validate_filename("12345678-1234-1234-1234-123456789abc.mp3")
    assert validate_filename("abcdef01-2345-6789-abcd-ef0123456789.mp3")


@pytest.mark.parametrize(
    "bad",
    [
        "../etc/passwd",
        "passwd",
        "12345678-1234-1234-1234-123456789abc.wav",
        "12345678-1234-1234-1234-123456789abc.mp3.exe",
        "../../12345678-1234-1234-1234-123456789abc.mp3",
        "12345678-1234-1234-1234-123456789abc",
        "",
    ],
)
def test_rechaza_nombres_inseguros(bad: str) -> None:
    assert not validate_filename(bad)


# ── Generación exitosa ─────────────────────────────────────────────


def test_sintesis_exitosa_devuelve_url_y_crea_archivo(output_dir: Path) -> None:
    provider = FakeProvider()
    service = _service(provider, output_dir)

    url = asyncio.run(service.synthesize("Hola, Reclamador."))

    assert url is not None
    assert url.startswith("/api/audio/")
    filename = url.rsplit("/", 1)[-1]
    assert validate_filename(filename)
    path = output_dir / filename
    assert path.is_file()
    assert path.read_bytes() == FAKE_MP3
    assert provider.calls == ["Hola, Reclamador."]


def test_manager_resuelve_el_archivo_guardado(output_dir: Path) -> None:
    service = _service(FakeProvider(), output_dir)
    url = asyncio.run(service.synthesize("Hola"))
    filename = url.rsplit("/", 1)[-1]

    resolved = service.manager.resolve(filename)
    assert resolved is not None
    assert resolved.is_file()


# ── Tolerancia a fallos ────────────────────────────────────────────


def test_timeout_devuelve_none(output_dir: Path) -> None:
    provider = FakeProvider(delay=1.0)
    service = _service(provider, output_dir, timeout=0.05)

    url = asyncio.run(service.synthesize("Hola"))

    assert url is None


def test_fallo_del_proveedor_devuelve_none(output_dir: Path) -> None:
    provider = FakeProvider(error=RuntimeError("servicio caído"))
    service = _service(provider, output_dir)

    url = asyncio.run(service.synthesize("Hola"))

    assert url is None


def test_audio_vacio_devuelve_none(output_dir: Path) -> None:
    provider = FakeProvider(audio=b"")
    service = _service(provider, output_dir)

    url = asyncio.run(service.synthesize("Hola"))

    assert url is None


def test_tts_deshabilitado_nunca_genera(output_dir: Path) -> None:
    provider = FakeProvider()
    service = _service(provider, output_dir, enabled=False)

    # Ni siquiera con generate_audio=True el interruptor maestro lo permite.
    assert asyncio.run(service.synthesize("Hola")) is None
    assert asyncio.run(service.synthesize("Hola", generate_audio=True)) is None
    assert provider.calls == []


def test_usuario_rechaza_audio(output_dir: Path) -> None:
    provider = FakeProvider()
    service = _service(provider, output_dir, enabled=True)

    url = asyncio.run(service.synthesize("Hola", generate_audio=False))

    assert url is None
    assert provider.calls == []


def test_fallo_no_expone_secretos_en_logs(
    output_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    provider = FakeProvider(
        error=RuntimeError("fallo api_key=secreto-123 nvapi-abcdefgh12345678")
    )
    service = _service(provider, output_dir)

    with caplog.at_level(logging.WARNING, logger="spark_rag.tts.service"):
        url = asyncio.run(service.synthesize("Hola"))

    assert url is None
    assert "secreto-123" not in caplog.text
    assert "nvapi-abcdefgh12345678" not in caplog.text


# ── Limpieza TTL ───────────────────────────────────────────────────


def test_limpieza_elimina_archivos_expirados(tmp_path: Path) -> None:
    manager = AudioFileManager(output_dir=tmp_path, ttl_seconds=60)
    filename = manager.save(FAKE_MP3)
    path = tmp_path / filename

    # Envejecer el archivo más allá del TTL.
    old = time.time() - 120
    os.utime(path, (old, old))

    removed = manager.cleanup()

    assert removed == 1
    assert not path.exists()


def test_limpieza_conserva_archivos_recientes(tmp_path: Path) -> None:
    manager = AudioFileManager(output_dir=tmp_path, ttl_seconds=600)
    filename = manager.save(FAKE_MP3)
    path = tmp_path / filename

    removed = manager.cleanup()

    assert removed == 0
    assert path.exists()


def test_guardar_dispara_limpieza_perezosa(tmp_path: Path) -> None:
    manager = AudioFileManager(output_dir=tmp_path, ttl_seconds=60)
    old_name = manager.save(FAKE_MP3)
    old_path = tmp_path / old_name
    old = time.time() - 120
    os.utime(old_path, (old, old))

    manager.save(FAKE_MP3)  # Debe purgar el antiguo.

    assert not old_path.exists()


def test_resolve_rechaza_nombre_invalido(tmp_path: Path) -> None:
    manager = AudioFileManager(output_dir=tmp_path, ttl_seconds=600)
    assert manager.resolve("../etc/passwd") is None
    assert manager.resolve("no-existe.mp3") is None


# ── Construcción desde configuración ───────────────────────────────


def test_build_desde_settings_deshabilitado(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        tts_enabled=False,
        tts_output_dir=tmp_path,
    )
    service = build_tts_service(settings)

    assert asyncio.run(service.synthesize("Hola")) is None


def test_build_desde_settings_proveedor_desconocido_usa_edge(tmp_path: Path) -> None:
    from spark_rag.tts.edge import EdgeTTSProvider

    settings = Settings(
        _env_file=None,
        tts_enabled=True,
        tts_provider="inexistente",
        tts_output_dir=tmp_path,
    )
    service = build_tts_service(settings)

    assert isinstance(service._provider, EdgeTTSProvider)

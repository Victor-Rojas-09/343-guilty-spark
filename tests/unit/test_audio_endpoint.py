"""Pruebas de seguridad y entrega del endpoint `GET /api/audio/{filename}` (Etapa 4).

Verifican la validación de nombres (anti path traversal), la entrega de un
archivo existente y el 404 controlado cuando no existe o expiró.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spark_rag.api import audio as audio_module
from spark_rag.api.main import app
from spark_rag.tts.manager import AudioFileManager
from spark_rag.tts.service import TTSService

FAKE_MP3 = b"ID3\x03\x00\x00\x00\x00\x00\x00fake-mp3"


class _DummyProvider:
    async def synthesize(self, text: str) -> bytes:  # pragma: no cover
        return FAKE_MP3


@pytest.fixture
def client_with_audio(tmp_path: Path):
    manager = AudioFileManager(output_dir=tmp_path, ttl_seconds=600)
    service = TTSService(
        provider=_DummyProvider(), manager=manager, timeout=5.0, enabled=True
    )
    original = audio_module.get_tts_service
    audio_module.get_tts_service = lambda: service
    client = TestClient(app, raise_server_exceptions=False)
    yield client, manager
    audio_module.get_tts_service = original


def test_entrega_archivo_existente(client_with_audio) -> None:
    client, manager = client_with_audio
    filename = manager.save(FAKE_MP3)

    response = client.get(f"/api/audio/{filename}")

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.content == FAKE_MP3
    assert response.headers.get("x-content-type-options") == "nosniff"


def test_archivo_inexistente_devuelve_404(client_with_audio) -> None:
    client, _ = client_with_audio

    response = client.get("/api/audio/12345678-1234-1234-1234-123456789abc.mp3")

    assert response.status_code == 404
    body = response.json()
    assert body["error"] == "audio_not_found"
    assert set(body) == {"error", "detail"}


@pytest.mark.parametrize(
    "bad_name",
    [
        "passwd",
        "passwd.txt",
        "archivo.wav",
        "no-es-uuid.mp3",
        "12345678-1234-1234-1234-123456789abc.mp3.exe",
    ],
)
def test_nombres_invalidos_devuelven_422(client_with_audio, bad_name: str) -> None:
    client, _ = client_with_audio

    response = client.get(f"/api/audio/{bad_name}")

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "invalid_filename"


@pytest.mark.parametrize(
    "traversal",
    [
        "..%2F..%2Fetc%2Fpasswd",
        "..%2F12345678-1234-1234-1234-123456789abc.mp3",
        "%2Fetc%2Fpasswd",
    ],
)
def test_path_traversal_rechazado(client_with_audio, traversal: str) -> None:
    client, _ = client_with_audio

    response = client.get(f"/api/audio/{traversal}")

    # El enrutador no casa la ruta (404) o el validador la rechaza (422);
    # en ningún caso se sirve un archivo fuera del directorio controlado.
    assert response.status_code in (404, 422)
    assert b"root:" not in response.content


def test_no_expone_trazas_ni_rutas(client_with_audio) -> None:
    client, _ = client_with_audio

    response = client.get("/api/audio/passwd")

    text = response.text
    for leak in ("Traceback", "/etc/", "passwd:"):
        assert leak not in text

"""Pruebas de integración TTS ↔ endpoint de chat (Etapa 4).

Criterios de aceptación:
1. TTS exitoso (con mock): `audio_url` apunta a un recurso válido y controlado.
2. Fallo de TTS: el chat devuelve 200, conserva `reply` y `audio_url` es null.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spark_rag.api import audio as audio_module
from spark_rag.api.chat import get_service
from spark_rag.api.main import app
from spark_rag.config import Settings
from spark_rag.rag.service import ChatService
from spark_rag.tts.base import TTSProvider
from spark_rag.tts.manager import AudioFileManager, validate_filename
from spark_rag.tts.service import TTSService, get_tts_service
from tests.unit.fakes import FakeChain, InMemoryStore

FAKE_MP3 = b"ID3\x03\x00\x00\x00\x00\x00\x00fake-mp3-bytes"


class FakeProvider(TTSProvider):
    def __init__(
        self,
        audio: bytes = FAKE_MP3,
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.audio = audio
        self.error = error
        self.delay = delay

    async def synthesize(self, text: str) -> bytes:
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.audio


@pytest.fixture
def chat_client(tmp_path: Path):
    store, chain = InMemoryStore(), FakeChain()
    service = ChatService(
        chain=chain,
        store=store,
        settings=Settings(_env_file=None, tts_enabled=False),
        model_name="modelo-test",
    )
    app.dependency_overrides[get_service] = lambda: service
    client = TestClient(app, raise_server_exceptions=False)

    manager = AudioFileManager(output_dir=tmp_path, ttl_seconds=600)

    def _install(provider: TTSProvider, *, enabled: bool = True, timeout: float = 5.0):
        tts = TTSService(
            provider=provider, manager=manager, timeout=timeout, enabled=enabled
        )
        # `_generate_audio` importa `get_tts_service` en tiempo de llamada.
        import spark_rag.tts.service as svc

        svc.get_tts_service = lambda: tts  # type: ignore[assignment]
        # El endpoint de entrega tiene su propia referencia importada.
        audio_module.get_tts_service = lambda: tts  # type: ignore[assignment]
        return tts

    yield client, manager, _install

    app.dependency_overrides.clear()
    import spark_rag.tts.service as svc

    svc.get_tts_service = get_tts_service  # restaurar (lru_cache original)
    audio_module.get_tts_service = get_tts_service  # restaurar


def test_tts_exitoso_genera_audio_url_valida(chat_client) -> None:
    client, manager, install = chat_client
    install(FakeProvider(), enabled=True)

    response = client.post(
        "/api/chat", json={"message": "Hola", "generate_audio": True}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Respuesta a: Hola"
    audio_url = body["audio_url"]
    assert audio_url is not None
    assert audio_url.startswith("/api/audio/")

    filename = audio_url.rsplit("/", 1)[-1]
    assert validate_filename(filename)
    assert (manager.output_dir / filename).is_file()

    # El recurso servido existe y devuelve el audio.
    served = client.get(audio_url)
    assert served.status_code == 200
    assert served.content == FAKE_MP3


def test_fallo_tts_conserva_reply_y_audio_url_null(chat_client) -> None:
    client, _, install = chat_client
    install(FakeProvider(error=RuntimeError("proveedor caído")), enabled=True)

    response = client.post(
        "/api/chat", json={"message": "Hola", "generate_audio": True}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Respuesta a: Hola"
    assert body["audio_url"] is None


def test_timeout_tts_conserva_reply_y_audio_url_null(chat_client) -> None:
    client, _, install = chat_client
    install(FakeProvider(delay=1.0), enabled=True, timeout=0.05)

    response = client.post(
        "/api/chat", json={"message": "Hola", "generate_audio": True}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Respuesta a: Hola"
    assert body["audio_url"] is None


def test_tts_deshabilitado_no_genera_audio(chat_client) -> None:
    client, _, install = chat_client
    install(FakeProvider(), enabled=False)

    response = client.post(
        "/api/chat", json={"message": "Hola", "generate_audio": True}
    )

    assert response.status_code == 200
    assert response.json()["audio_url"] is None


def test_usuario_desactiva_audio(chat_client) -> None:
    client, _, install = chat_client
    install(FakeProvider(), enabled=True)

    response = client.post(
        "/api/chat", json={"message": "Hola", "generate_audio": False}
    )

    assert response.status_code == 200
    assert response.json()["audio_url"] is None


def test_fallo_tts_no_expone_secretos(chat_client) -> None:
    client, _, install = chat_client
    install(
        FakeProvider(error=RuntimeError("api_key=secreto-xyz nvapi-1234567890")),
        enabled=True,
    )

    response = client.post(
        "/api/chat", json={"message": "Hola", "generate_audio": True}
    )

    assert response.status_code == 200
    text = response.text
    assert "secreto-xyz" not in text
    assert "nvapi-1234567890" not in text

"""Pruebas del endpoint SSE `POST /api/chat/stream` (Etapa 4).

Usan dobles (`FakeChain`, `InMemoryStore`) para no depender de PostgreSQL ni
de un modelo real. Verifican la secuencia de eventos start/chunk/done, el
manejo de errores y que el payload `done` respeta el contrato.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from spark_rag.api.chat import get_service
from spark_rag.api.main import app
from spark_rag.config import Settings
from spark_rag.rag.errors import LLMUnavailable, RetrievalUnavailable
from spark_rag.rag.service import ChatService
from tests.unit.fakes import FakeChain, InMemoryStore


@pytest.fixture
def client_and_fakes():
    store, chain = InMemoryStore(), FakeChain()
    service = ChatService(
        chain=chain,
        store=store,
        settings=Settings(_env_file=None, tts_enabled=False),
        model_name="modelo-test",
    )
    app.dependency_overrides[get_service] = lambda: service
    client = TestClient(app, raise_server_exceptions=False)
    yield client, store, chain
    app.dependency_overrides.clear()


def _parse_events(body: str) -> list[tuple[str, dict]]:
    """Parsea un cuerpo SSE completo en lista de (event, data)."""
    events: list[tuple[str, dict]] = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event = None
        data = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = line[len("data: "):]
        if event is not None:
            try:
                parsed = json.loads(data) if data else {}
            except json.JSONDecodeError:
                parsed = {"raw": data}
            events.append((event, parsed))
    return events


def test_flujo_start_chunk_done(client_and_fakes) -> None:
    client, _, _ = client_and_fakes

    with client.stream("POST", "/api/chat/stream", json={"message": "Hola"}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    events = _parse_events(body)
    names = [name for name, _ in events]

    assert names[0] == "start"
    assert names[-1] == "done"
    assert "chunk" in names

    # El evento done respeta el contrato de /api/chat.
    done = dict(events)["done"]
    assert done["reply"] == "Respuesta a: Hola"
    assert done["mood"] in {"idle", "thinking", "enthusiastic", "rampant"}
    assert done["sources"] == ["history/dossier.pdf"]
    assert done["audio_url"] is None
    assert done["session_id"]
    assert isinstance(done["source_details"], list)


def test_los_chunks_reconstruyen_el_reply(client_and_fakes) -> None:
    client, _, _ = client_and_fakes

    with client.stream(
        "POST", "/api/chat/stream", json={"message": "Cuéntame de Chakas"}
    ) as resp:
        body = "".join(resp.iter_text())

    events = _parse_events(body)
    chunks = [data["text"] for name, data in events if name == "chunk"]
    reconstructed = " ".join(chunks)
    done = dict(events)["done"]

    assert reconstructed == done["reply"]


def test_start_incluye_session_id_en_segundo_turno(client_and_fakes) -> None:
    client, _, _ = client_and_fakes

    with client.stream("POST", "/api/chat/stream", json={"message": "Hola"}) as resp:
        body = "".join(resp.iter_text())
    session_id = dict(_parse_events(body))["done"]["session_id"]

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "¿Y después?", "session_id": session_id},
    ) as resp:
        body2 = "".join(resp.iter_text())

    events = _parse_events(body2)
    start = dict(events)["start"]
    assert start["session_id"] == session_id


def test_error_llm_emite_evento_error(client_and_fakes) -> None:
    client, _, chain = client_and_fakes
    chain.error = LLMUnavailable("quota exceeded")

    with client.stream("POST", "/api/chat/stream", json={"message": "Hola"}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    events = _parse_events(body)
    names = [name for name, _ in events]
    assert "error" in names
    assert "done" not in names
    error = dict(events)["error"]
    assert error["error"] == "llm_unavailable"
    assert "quota exceeded" not in error["detail"]


def test_error_recuperacion_emite_evento_error(client_and_fakes) -> None:
    client, _, chain = client_and_fakes
    chain.error = RetrievalUnavailable("postgresql://user:secret@db")

    with client.stream("POST", "/api/chat/stream", json={"message": "Hola"}) as resp:
        body = "".join(resp.iter_text())

    events = _parse_events(body)
    error = dict(events)["error"]
    assert error["error"] == "retrieval_unavailable"
    assert "secret" not in error["detail"]
    assert "postgresql" not in error["detail"]


def test_sesion_inexistente_emite_error(client_and_fakes) -> None:
    client, _, _ = client_and_fakes
    from uuid import uuid4

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "Hola", "session_id": str(uuid4())},
    ) as resp:
        body = "".join(resp.iter_text())

    events = _parse_events(body)
    error = dict(events)["error"]
    assert error["error"] == "session_not_found"


def test_mensaje_vacio_rechazado_antes_del_stream(client_and_fakes) -> None:
    client, _, _ = client_and_fakes

    resp = client.post("/api/chat/stream", json={"message": ""})

    # La validación de Pydantic ocurre antes de abrir el stream.
    assert resp.status_code == 422
    assert resp.json()["error"] == "invalid_request"

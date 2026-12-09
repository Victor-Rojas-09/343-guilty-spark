"""Pruebas del rate limiting básico de los endpoints de chat (Etapa 4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from spark_rag.api import security
from spark_rag.api.chat import get_service
from spark_rag.api.main import app
from spark_rag.api.security import RateLimiter, reset_rate_limiter
from spark_rag.config import Settings
from spark_rag.rag.service import ChatService
from tests.unit.fakes import FakeChain, InMemoryStore


def _fake_request(ip: str = "1.2.3.4", forwarded: str | None = None):
    headers = {}
    if forwarded:
        headers["x-forwarded-for"] = forwarded
    return SimpleNamespace(
        headers=headers,
        client=SimpleNamespace(host=ip),
    )


# ── Unidad: clase RateLimiter ──────────────────────────────────────


def test_permite_hasta_el_limite() -> None:
    limiter = RateLimiter(max_requests=3, window_seconds=60)
    req = _fake_request()

    assert limiter.check(req) is None
    assert limiter.check(req) is None
    assert limiter.check(req) is None


def test_bloquea_al_superar_el_limite() -> None:
    limiter = RateLimiter(max_requests=2, window_seconds=60)
    req = _fake_request()

    assert limiter.check(req) is None
    assert limiter.check(req) is None
    blocked = limiter.check(req)

    assert blocked is not None
    assert blocked.status_code == 429
    assert b"rate_limit_exceeded" in blocked.body


def test_ips_distintas_tienen_contadores_independientes() -> None:
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.check(_fake_request(ip="1.1.1.1")) is None
    assert limiter.check(_fake_request(ip="2.2.2.2")) is None
    assert limiter.check(_fake_request(ip="1.1.1.1")) is not None


def test_respeta_x_forwarded_for() -> None:
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    forwarded = _fake_request(ip="10.0.0.1", forwarded="9.9.9.9, 10.0.0.1")
    assert limiter.check(forwarded) is None
    # Misma IP reenviada => bloqueada.
    again = _fake_request(ip="10.0.0.1", forwarded="9.9.9.9")
    assert limiter.check(again) is not None


def test_reset_limpia_contadores() -> None:
    limiter = RateLimiter(max_requests=1, window_seconds=60)
    req = _fake_request()

    assert limiter.check(req) is None
    assert limiter.check(req) is not None
    limiter.reset()
    assert limiter.check(req) is None


# ── Integración: endpoint /api/chat ────────────────────────────────


@pytest.fixture
def limited_client(monkeypatch):
    reset_rate_limiter()
    store, chain = InMemoryStore(), FakeChain()
    service = ChatService(
        chain=chain,
        store=store,
        settings=Settings(_env_file=None, tts_enabled=False),
        model_name="modelo-test",
    )
    app.dependency_overrides[get_service] = lambda: service

    # Forzar un limiter de 2 peticiones por minuto.
    fixed = RateLimiter(max_requests=2, window_seconds=60)
    monkeypatch.setattr(security, "get_rate_limiter", lambda: fixed)

    client = TestClient(app, raise_server_exceptions=False)
    yield client
    app.dependency_overrides.clear()
    reset_rate_limiter()


def test_endpoint_chat_devuelve_429_al_exceder(limited_client) -> None:
    client = limited_client

    r1 = client.post("/api/chat", json={"message": "uno"})
    r2 = client.post("/api/chat", json={"message": "dos"})
    r3 = client.post("/api/chat", json={"message": "tres"})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    body = r3.json()
    assert body["error"] == "rate_limit_exceeded"
    assert "Retry-After" in r3.headers


def test_endpoint_stream_tambien_limita(limited_client) -> None:
    client = limited_client

    r1 = client.post("/api/chat/stream", json={"message": "uno"})
    r2 = client.post("/api/chat/stream", json={"message": "dos"})
    r3 = client.post("/api/chat/stream", json={"message": "tres"})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429


def test_error_429_no_expone_detalles_internos(limited_client) -> None:
    client = limited_client
    client.post("/api/chat", json={"message": "uno"})
    client.post("/api/chat", json={"message": "dos"})
    response = client.post("/api/chat", json={"message": "tres"})

    text = response.text
    for leak in ("Traceback", "postgresql://", "GEMINI_API_KEY"):
        assert leak not in text

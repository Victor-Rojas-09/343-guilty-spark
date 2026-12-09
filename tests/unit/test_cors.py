"""Pruebas de configuración de CORS (Etapa 4).

Verifican que CORS ya no es abierto (`*`) por defecto y que respeta el origen
configurado en `CORS_ORIGINS`.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from spark_rag.api import main
from spark_rag.api.main import app
from spark_rag.db.connection import DatabaseStatus

ALLOWED = "http://localhost:8000"
DISALLOWED = "http://evil.example"


@pytest.fixture(autouse=True)
def _sin_base_de_datos(monkeypatch: pytest.MonkeyPatch) -> None:
    # Evita que /health intente conectar a PostgreSQL real.
    monkeypatch.setattr(
        main,
        "check_database",
        lambda: DatabaseStatus(ok=True, server_version="16", pgvector_version="0.8.0"),
    )


def test_origen_permitido_recibe_cabecera_cors() -> None:
    client = TestClient(app)

    response = client.get("/health", headers={"Origin": ALLOWED})

    assert response.headers.get("access-control-allow-origin") == ALLOWED


def test_origen_no_permitido_no_recibe_cabecera_cors() -> None:
    client = TestClient(app)

    response = client.get("/health", headers={"Origin": DISALLOWED})

    assert response.headers.get("access-control-allow-origin") is None


def test_preflight_origen_no_permitido_sin_cabecera() -> None:
    client = TestClient(app)

    response = client.options(
        "/api/chat",
        headers={
            "Origin": DISALLOWED,
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.headers.get("access-control-allow-origin") is None


def test_cors_no_es_comodin_por_defecto() -> None:
    client = TestClient(app)

    response = client.get("/health", headers={"Origin": ALLOWED})

    # El valor por defecto no debe ser "*".
    assert response.headers.get("access-control-allow-origin") != "*"

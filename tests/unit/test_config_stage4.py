"""Pruebas de las nuevas variables de configuración de la Etapa 4.

Cubren TTS, CORS y rate limiting en `Settings`.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spark_rag.config import Settings


def test_defaults_etapa4() -> None:
    settings = Settings(_env_file=None)

    assert settings.tts_enabled is False
    assert settings.tts_provider == "edge"
    assert settings.tts_voice == "en-GB-RyanNeural"
    assert settings.tts_timeout_seconds == 15.0
    assert settings.tts_ttl_seconds == 600
    assert settings.cors_origins == "http://localhost:8000"
    assert settings.rate_limit_per_minute == 30


def test_tts_output_dir_por_defecto() -> None:
    settings = Settings(_env_file=None)
    assert str(settings.tts_output_dir).replace("\\", "/") == "/tmp/spark_tts"


def test_tts_deshabilitado_por_defecto_es_seguro() -> None:
    # El TTS debe estar apagado por defecto para no requerir red en el arranque.
    assert Settings(_env_file=None).tts_enabled is False


def test_lee_tts_desde_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TTS_ENABLED", "true")
    monkeypatch.setenv("TTS_PROVIDER", "edge")
    monkeypatch.setenv("TTS_VOICE", "es-ES-AlvaroNeural")
    monkeypatch.setenv("TTS_TIMEOUT_SECONDS", "8")
    monkeypatch.setenv("TTS_TTL_SECONDS", "120")

    settings = Settings(_env_file=None)

    assert settings.tts_enabled is True
    assert settings.tts_voice == "es-ES-AlvaroNeural"
    assert settings.tts_timeout_seconds == 8.0
    assert settings.tts_ttl_seconds == 120


def test_lee_cors_y_rate_limit_desde_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example,https://b.example")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "10")

    settings = Settings(_env_file=None)

    assert settings.cors_origins == "https://a.example,https://b.example"
    assert settings.rate_limit_per_minute == 10


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tts_timeout_seconds", 0),
        ("tts_timeout_seconds", 120),
        ("tts_ttl_seconds", 10),
        ("tts_ttl_seconds", 99999),
        ("rate_limit_per_minute", 0),
        ("rate_limit_per_minute", 5000),
    ],
)
def test_valores_fuera_de_rango_rechazados(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})

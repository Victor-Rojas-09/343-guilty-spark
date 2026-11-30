import importlib

import pytest

MODULES = (
    "spark_rag.config",
    "spark_rag.db",
    "spark_rag.db.connection",
    "spark_rag.db.models",
    "spark_rag.db.sessions",
    "spark_rag.ingestion",
    "spark_rag.ingestion.pipeline",
    "spark_rag.rag",
    "spark_rag.rag.retriever",
    "spark_rag.api.main",
)


@pytest.fixture(autouse=True)
def _configuracion_aislada(monkeypatch: pytest.MonkeyPatch) -> None:
    from spark_rag.config import Settings

    settings = Settings(_env_file=None)
    monkeypatch.setattr("spark_rag.config.get_settings", lambda: settings)


@pytest.mark.parametrize("module_name", MODULES)
def test_modulo_principal_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__name__ == module_name

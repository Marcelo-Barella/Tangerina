import pytest

from chatbot import embedding_service
from chatbot.embedding_service import (
    OpenAIEmbeddingService,
    SentenceTransformerEmbeddingService,
    create_embedding_service,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("EMBEDDING_PROVIDER", "OPENAI_API_KEY", "SENTENCE_TRANSFORMER_MODEL"):
        monkeypatch.delenv(name, raising=False)


def _set_local_embeddings(monkeypatch, installed):
    monkeypatch.setattr(
        embedding_service.importlib.util,
        "find_spec",
        lambda name: object() if installed and name == "sentence_transformers" else None,
    )


def test_openai_provider_does_not_need_local_embeddings(monkeypatch):
    _set_local_embeddings(monkeypatch, False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    assert isinstance(create_embedding_service(), OpenAIEmbeddingService)


@pytest.mark.parametrize("provider", ["sentence_transformers", "openai", "unknown"])
def test_missing_local_embeddings_disables_service(monkeypatch, caplog, provider):
    _set_local_embeddings(monkeypatch, False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", provider)

    assert create_embedding_service() is None
    assert "INSTALL_LOCAL_EMBEDDINGS=true" in caplog.text


@pytest.mark.parametrize("provider", ["sentence_transformers", "openai", "unknown"])
def test_installed_local_embeddings_are_used(monkeypatch, provider):
    _set_local_embeddings(monkeypatch, True)
    monkeypatch.setenv("EMBEDDING_PROVIDER", provider)
    monkeypatch.setenv("SENTENCE_TRANSFORMER_MODEL", "custom-model")

    service = create_embedding_service()

    assert isinstance(service, SentenceTransformerEmbeddingService)
    assert service.model_name == "custom-model"

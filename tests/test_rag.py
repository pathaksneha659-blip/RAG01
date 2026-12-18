"""Offline tests for grounded-answer refusal behavior."""

from types import SimpleNamespace

from langchain_core.documents import Document

from app import rag
from app.config import Settings
from app.rag import REFUSAL, RagService


class LowRelevanceStore:
    """Return one chunk that is below the configured answer threshold."""

    def similarity_search_with_relevance_scores(self, question: str, k: int):
        return [
            (
                Document(
                    page_content="The document discusses office furniture.",
                    metadata={"filename": "guide.pdf", "page_number": 1},
                ),
                0.1,
            )
        ]


def test_answer_refuses_when_no_retrieved_chunk_clears_threshold(monkeypatch) -> None:
    service = RagService(Settings(relevance_threshold=0.25))
    monkeypatch.setattr(service, "_vector_store", LowRelevanceStore())

    result = service.answer_question("What is the password policy?", top_k=4)

    assert result["answer"] == REFUSAL
    assert result["sources"] == []
    assert result["retrieved_chunks"][0]["filename"] == "guide.pdf"
    assert result["api_cost_usd"] is None


def test_vector_store_uses_local_embeddings_without_groq_key(monkeypatch) -> None:
    created: dict[str, object] = {}

    class FakeEmbeddings:
        def __init__(self, model_name: str) -> None:
            created["model_name"] = model_name

    class FakeChroma:
        def __init__(self, **kwargs) -> None:
            created.update(kwargs)

    monkeypatch.setattr(rag, "FastEmbedEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(rag, "Chroma", FakeChroma)
    settings = Settings(_env_file=None, groq_api_key=None)

    store = RagService(settings)._store()

    assert isinstance(store, FakeChroma)
    assert created["model_name"] == "BAAI/bge-small-en-v1.5"
    assert isinstance(created["embedding_function"], FakeEmbeddings)


def test_answer_uses_configured_groq_model_and_cites_evidence(monkeypatch) -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-key",
        groq_model="test-groq-model",
        relevance_threshold=0.25,
    )
    service = RagService(settings)
    monkeypatch.setattr(
        service,
        "_vector_store",
        SimpleNamespace(
            similarity_search_with_relevance_scores=lambda question, k: [
                (
                    Document(
                        page_content="The office opens at nine.",
                        metadata={"filename": "guide.pdf", "page_number": 2},
                    ),
                    0.9,
                )
            ]
        ),
    )
    model_config: dict[str, object] = {}

    class FakeChatGroq:
        def __init__(self, **kwargs) -> None:
            model_config.update(kwargs)

        def invoke(self, messages):
            return SimpleNamespace(content="The office opens at nine [guide.pdf, page 2].")

    monkeypatch.setattr(rag, "ChatGroq", FakeChatGroq)

    result = service.answer_question("When does the office open?", top_k=4)

    assert model_config == {
        "model": "test-groq-model",
        "temperature": 0,
        "api_key": "test-groq-key",
    }
    assert result["answer"] == "The office opens at nine [guide.pdf, page 2]."
    assert result["sources"] == [{"filename": "guide.pdf", "page_number": 2}]
    assert result["api_cost_usd"] is None

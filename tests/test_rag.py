"""Offline tests for grounded-answer refusal behavior."""

from langchain_core.documents import Document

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

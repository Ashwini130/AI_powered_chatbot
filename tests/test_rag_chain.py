"""
Tests for the RAG chain using a local mock embedder.
"""

import numpy as np

from app.services.embedder import BaseEmbedder
from app.services.firecrawl_search import FirecrawlDocument
from app.services.rag_chain import RAGChain
from app.services.vector_store import FaissVectorStore


class _MockEmbedder(BaseEmbedder):
    """Deterministic embedder for RAG tests."""

    def __init__(self):
        self.dimension = 384

    def embed(self, texts: list[str]) -> np.ndarray:
        import hashlib

        vectors = []
        for text in texts:
            h = hashlib.md5(text.encode()).digest()
            vec = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
            vec = np.tile(vec, self.dimension // len(vec) + 1)[: self.dimension]
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm > 0 else vec)
        return np.asarray(vectors, dtype=np.float32)


class _MockLLM:
    def generate(self, prompt, contexts, question):
        if not contexts:
            return "No context."
        return f"Based on context: {contexts[0][:80]}"


class _MockWebSearch:
    def __init__(self, docs=None):
        self.docs = docs or []
        self.calls = 0

    @property
    def is_available(self):
        return True

    def search(self, query: str):
        self.calls += 1
        return self.docs


def _make_chain(tmp_path=None) -> RAGChain:
    if tmp_path is None:
        raise ValueError("tmp_path is required for FAISS-backed tests.")
    store = FaissVectorStore(
        index_file=tmp_path / "faiss.index",
        texts_file=tmp_path / "texts.json",
    )
    return RAGChain(
        embedder=_MockEmbedder(),
        vector_store=store,
        llm=_MockLLM(),
        top_k=2,
    )


def test_rag_answer_returns_contextual_response(tmp_path):
    chain = _make_chain(tmp_path)
    chunks = [
        "Hypertension may present with headaches, dizziness, and blurred vision.",
        "Diabetes mellitus is associated with increased blood glucose levels.",
    ]
    chain.index_documents(chunks)
    result = chain.answer("What are common symptoms of hypertension?")
    assert "answer" in result
    assert len(result["answer"]) > 0
    assert len(result["sources"]) > 0


def test_rag_triggers_web_fallback_when_faiss_score_low(tmp_path):
    docs = [
        FirecrawlDocument(
            url="https://example.com/flu",
            title="Flu symptoms",
            text="Flu symptoms include fever, cough, sore throat, and body aches.",
        )
    ]
    chain = _make_chain(tmp_path)
    chain.web_search = _MockWebSearch(docs=docs)
    chain.web_fallback_min_faiss_score = 0.95
    chain.index_documents(["Unrelated encyclopedic material with very low lexical overlap."])

    result = chain.answer("What are common flu symptoms?", use_web_search=True)

    assert result["web_search_triggered"] is True
    assert result["web_search_used"] is True
    assert any(source.get("source_type") == "firecrawl" for source in result["sources"])


def test_rag_skips_web_fallback_when_disabled(tmp_path):
    docs = [
        FirecrawlDocument(
            url="https://example.com/hypertension",
            title="Hypertension",
            text="Hypertension can present with headaches and dizziness.",
        )
    ]
    chain = _make_chain(tmp_path)
    mock_web = _MockWebSearch(docs=docs)
    chain.web_search = mock_web
    chain.web_fallback_min_faiss_score = 0.95
    chain.index_documents(["Completely unrelated context."])

    result = chain.answer("What are symptoms of hypertension?", use_web_search=False)

    assert result["web_search_triggered"] is False
    assert result["web_search_used"] is False
    assert mock_web.calls == 0

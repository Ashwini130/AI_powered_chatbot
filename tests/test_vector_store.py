from unittest.mock import MagicMock, patch

import numpy as np

from app import create_app
from app.config import Settings
from app.services.vector_store import FaissVectorStore, build_vector_store


def test_faiss_vector_store_persists_and_queries(tmp_path):
    index_file = tmp_path / "faiss.index"
    texts_file = tmp_path / "texts.json"
    store = FaissVectorStore(index_file=index_file, texts_file=texts_file)

    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.9, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    texts = ["heart disease", "diabetes", "cardiology"]
    store.upsert(vectors=vectors, texts=texts)

    reloaded = FaissVectorStore(index_file=index_file, texts_file=texts_file)
    results = reloaded.query(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2)

    assert reloaded.is_populated
    assert reloaded.item_count == 3
    assert [item["text"] for item in results] == ["heart disease", "cardiology"]
    assert results[0]["score"] >= results[1]["score"]


def test_build_vector_store_accepts_legacy_aliases():
    for provider in ("faiss", "persistent", "local"):
        settings = Settings(
            llm_provider="hf",
            embedding_provider="hf",
            vector_store_provider=provider,
            bootstrap_data_dir="data",
            chunk_size=800,
            chunk_overlap=120,
            top_k=4,
            hf_embed_model="intfloat/e5-small-v2",
            hf_embed_device="cpu",
            hf_llm_model="microsoft/Phi-3-mini-4k-instruct",
            hf_llm_max_new_tokens=400,
            hf_api_token="test-token",
            mcp_filesystem_enabled=False,
            mcp_allowed_roots=[],
            mcp_runtime_max_files=3,
            mcp_runtime_max_chars_per_file=2200,
            mcp_ingestion_max_files=40,
            mcp_ingestion_max_chars_per_file=200000,
            firecrawl_enabled=False,
            firecrawl_api_key=None,
            firecrawl_base_url="https://api.firecrawl.dev",
            firecrawl_top_k=3,
            firecrawl_max_chars_per_result=2200,
            firecrawl_allowed_domains=[],
            firecrawl_min_faiss_score=0.55,
        )
        assert isinstance(build_vector_store(settings), FaissVectorStore)


def test_create_app_skips_bootstrap_when_store_is_populated():
    mock_store = MagicMock()
    mock_store.is_populated = True
    mock_store.item_count = 2

    with patch("app.build_embedder", return_value=MagicMock()), \
         patch("app.build_llm", return_value=MagicMock()), \
         patch("app.build_vector_store", return_value=mock_store), \
         patch("app.register_routes"), \
         patch("app.load_documents") as load_documents, \
         patch("app.split_documents") as split_documents:
        app = create_app()

    assert app is not None
    load_documents.assert_not_called()
    split_documents.assert_not_called()

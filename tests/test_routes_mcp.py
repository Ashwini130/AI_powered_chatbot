from flask import Flask

from app.config import Settings
from app.routes import register_routes
from app.services.mcp_filesystem import MCPFilesystemService


class _DummyChain:
    def __init__(self):
        self.last_answer_kwargs = None
        self.indexed_chunks = []

    def answer(self, question: str, **kwargs):
        self.last_answer_kwargs = kwargs
        return {
            "question": question,
            "answer": "ok",
            "sources": [],
            "runtime_mcp_used": kwargs.get("use_runtime_mcp", False),
            "web_search_triggered": False,
            "web_search_used": False,
            "web_search_error": None,
            "top_faiss_score": 0.0,
            "retrieval_strategy": "faiss_only",
        }

    def index_documents(self, chunks):
        self.indexed_chunks.extend(chunks)


def _make_test_app(tmp_path) -> tuple[Flask, _DummyChain]:
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    chain = _DummyChain()
    mcp_fs = MCPFilesystemService(
        enabled=True,
        allowed_roots=[str(allowed_root)],
        runtime_max_files=3,
        runtime_max_chars_per_file=1000,
        ingestion_max_files=40,
        ingestion_max_chars_per_file=1000,
    )

    app = Flask(__name__)
    app.config["TESTING"] = True
    app.config["RAG_CHAIN"] = chain
    app.config["MCP_FILESYSTEM"] = mcp_fs
    app.config["SETTINGS"] = Settings(
        llm_provider="hf",
        embedding_provider="hf",
        vector_store_provider="faiss",
        bootstrap_data_dir="data",
        chunk_size=120,
        chunk_overlap=20,
        top_k=4,
        hf_embed_model="intfloat/e5-small-v2",
        hf_embed_device="cpu",
        hf_llm_model="microsoft/Phi-3-mini-4k-instruct",
        hf_llm_max_new_tokens=400,
        hf_api_token="test-token",
        mcp_filesystem_enabled=True,
        mcp_allowed_roots=[str(allowed_root)],
        mcp_runtime_max_files=3,
        mcp_runtime_max_chars_per_file=1000,
        mcp_ingestion_max_files=40,
        mcp_ingestion_max_chars_per_file=1000,
        firecrawl_enabled=False,
        firecrawl_api_key=None,
        firecrawl_base_url="https://api.firecrawl.dev",
        firecrawl_top_k=3,
        firecrawl_max_chars_per_result=2200,
        firecrawl_allowed_domains=[],
        firecrawl_min_faiss_score=0.55,
    )
    register_routes(app)
    return app, chain


def test_chat_passes_runtime_mcp_parameters(tmp_path):
    app, chain = _make_test_app(tmp_path)
    client = app.test_client()
    response = client.post(
        "/api/chat",
        json={
            "question": "what is flu",
            "use_runtime_mcp": True,
            "runtime_paths": ["C:\\tmp\\flu.txt"],
        },
    )
    assert response.status_code == 200
    assert chain.last_answer_kwargs["use_runtime_mcp"] is True
    assert chain.last_answer_kwargs["runtime_paths"] == ["C:\\tmp\\flu.txt"]
    assert chain.last_answer_kwargs["use_web_search"] is True


def test_mcp_ingest_requires_explicit_confirmation(tmp_path):
    app, _ = _make_test_app(tmp_path)
    client = app.test_client()
    response = client.post("/api/mcp/files/ingest", json={"paths": ["C:\\tmp\\flu.txt"], "confirm": False})
    assert response.status_code == 400
    assert "confirmation" in response.get_json()["error"].lower()


def test_mcp_preview_and_ingest_flow(tmp_path):
    app, chain = _make_test_app(tmp_path)
    client = app.test_client()
    allowed_root = tmp_path / "allowed"
    file_path = allowed_root / "flu.txt"
    file_path.write_text(
        "Influenza is a viral infection that affects the respiratory tract. "
        "Symptoms can include fever, cough, sore throat, muscle aches, and fatigue.",
        encoding="utf-8",
    )

    preview = client.post(
        "/api/mcp/files/preview",
        json={"directory": str(allowed_root), "recursive": False},
    )
    assert preview.status_code == 200
    files = preview.get_json()["files"]
    assert str(file_path.resolve()) in files

    ingest = client.post(
        "/api/mcp/files/ingest",
        json={"paths": [str(file_path)], "confirm": True},
    )
    assert ingest.status_code == 200
    payload = ingest.get_json()
    assert payload["ingested_file_count"] == 1
    assert payload["chunk_count"] > 0
    assert len(chain.indexed_chunks) > 0

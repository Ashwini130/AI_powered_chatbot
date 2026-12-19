import numpy as np

from app.config import Settings
from app.services import embedder as embedder_module
from app.services.embedder import HuggingFaceEmbedder, build_embedder
from app.services.evaluation import load_eval_dataset, score_case, token_f1


def test_token_f1_is_full_match_when_same_text():
    assert token_f1("Blood glucose is elevated", "Blood glucose is elevated") == 1.0


def test_score_case_computes_retrieval_and_answer_metrics():
    case = {
        "question": "What are common symptoms of hypertension?",
        "ground_truth": "Common symptoms include headache and dizziness.",
        "must_include": ["headache", "dizziness"],
    }
    result = {
        "answer": "Common symptoms include headache and dizziness.",
        "sources": [
            {"text": "Hypertension can present with headache and dizziness."},
            {"text": "Unrelated context that does not match."},
        ],
    }

    metrics = score_case(case, result)

    assert metrics["answer_relevancy"] == 1.0
    assert metrics["context_recall"] == 1.0
    assert metrics["context_precision"] == 0.5
    assert metrics["faithfulness_proxy"] >= 0.4
    assert metrics["overall_score"] is not None


def test_load_eval_dataset_supports_jsonl(tmp_path):
    dataset_path = tmp_path / "eval.jsonl"
    dataset_path.write_text(
        '{"question":"Q1","ground_truth":"A1"}\n{"question":"Q2","ground_truth":"A2"}\n',
        encoding="utf-8",
    )

    rows = load_eval_dataset(dataset_path)
    assert len(rows) == 2


def test_build_embedder_uses_hf_when_configured(monkeypatch):
    class DummySentenceTransformer:
        def __init__(self, model_name, device):
            self.model_name = model_name
            self.device = device

        def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
            return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(embedder_module, "SentenceTransformer", DummySentenceTransformer)

    settings = Settings(
        llm_provider="hf",
        embedding_provider="hf",
        vector_store_provider="faiss",
        bootstrap_data_dir="data",
        chunk_size=350,
        chunk_overlap=60,
        top_k=5,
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

    embedder = build_embedder(settings)

    assert isinstance(embedder, HuggingFaceEmbedder)
    assert embedder.model_name == "intfloat/e5-small-v2"
    assert embedder.embed(["one", "two"]).shape == (2, 2)

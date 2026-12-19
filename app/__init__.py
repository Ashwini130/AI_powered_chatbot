from flask import Flask
from pathlib import Path

from app.config import Settings
from app.routes import register_routes
from app.services.document_loader import load_documents, split_documents
from app.services.embedder import build_embedder
from app.services.firecrawl_search import build_firecrawl_search
from app.services.llm import build_llm
from app.services.mcp_filesystem import MCPFilesystemService
from app.services.rag_chain import RAGChain
from app.services.vector_store import build_vector_store


def create_app() -> Flask:
    settings = Settings.from_env()
    project_root = Path(__file__).resolve().parent.parent

    app = Flask(__name__)
    app.config["SETTINGS"] = settings

    print(f"\n[CONFIG] Embed provider: {settings.embedding_provider}")
    print(f"[CONFIG] Embed model:    {settings.hf_embed_model}")
    print(f"[CONFIG] LLM provider:   {settings.llm_provider}")
    print(f"[CONFIG] LLM model:      {settings.hf_llm_model}")
    print(f"[CONFIG] MCP runtime:  {'enabled' if settings.mcp_filesystem_enabled else 'disabled'}")
    print(f"[CONFIG] Firecrawl:    {'enabled' if settings.firecrawl_enabled else 'disabled'}")

    embedder = build_embedder(settings)
    vector_store = build_vector_store(settings)
    llm = build_llm(settings)
    mcp_filesystem = MCPFilesystemService.from_settings(settings)
    firecrawl_search = build_firecrawl_search(settings)

    chain = RAGChain(
        embedder=embedder,
        vector_store=vector_store,
        llm=llm,
        top_k=settings.top_k,
        mcp_filesystem=mcp_filesystem,
        web_search=firecrawl_search,
        web_fallback_min_faiss_score=settings.firecrawl_min_faiss_score,
    )

    if vector_store.is_populated:
        print(f"[INFO]  ✓ {vector_store.item_count} embeddings loaded from cache — skipping indexing")
    elif settings.bootstrap_data_dir:
        data_dir = Path(settings.bootstrap_data_dir)
        if not data_dir.is_absolute():
            data_dir = project_root / data_dir
        pdf_files = sorted(data_dir.glob("*.pdf"))
        text_files = sorted(data_dir.glob("*.txt"))
        print(f"[INGEST] Source directory: {data_dir}")
        print(f"[INGEST] Found {len(pdf_files)} PDF file(s) and {len(text_files)} text file(s)")
        if pdf_files:
            print(f"[INGEST] PDF: {pdf_files[0].name}" if len(pdf_files) == 1 else "[INGEST] PDFs: " + ", ".join(path.name for path in pdf_files))

        docs = load_documents(str(data_dir))
        print(f"[INGEST] Extracted {len(docs)} document page(s) from source files")
        chunks = split_documents(docs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
        print(f"[INGEST] Prepared {len(chunks)} chunk(s) for Hugging Face embeddings")
        if chunks:
            print(f"[INFO]  Indexing {len(chunks)} chunks (first run — takes several minutes)...")
            chain.index_documents(chunks)
        else:
            print("[WARN]  No documents found in data/ folder.")

    app.config["RAG_CHAIN"] = chain
    app.config["MCP_FILESYSTEM"] = mcp_filesystem
    register_routes(app)

    return app

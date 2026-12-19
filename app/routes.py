from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from app.config import Settings
from app.services.document_loader import split_documents
from app.services.mcp_filesystem import MCPFilesystemService
from app.services.rag_chain import RAGChain



def register_routes(app: Flask) -> None:
    def _parse_runtime_paths(value: object) -> list[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            items = [item.strip() for item in value.replace(",", "\n").splitlines()]
            return [item for item in items if item]
        return []

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question", "")).strip()
        if not question:
            return jsonify({"error": "Question is required."}), 400
        use_runtime_mcp = bool(payload.get("use_runtime_mcp", False))
        runtime_paths = _parse_runtime_paths(payload.get("runtime_paths"))
        use_web_search = bool(payload.get("use_web_search", True))
        force_web_search = bool(payload.get("force_web_search", False))

        chain: RAGChain = app.config["RAG_CHAIN"]
        result = chain.answer(
            question,
            use_runtime_mcp=use_runtime_mcp,
            runtime_paths=runtime_paths,
            use_web_search=use_web_search,
            force_web_search=force_web_search,
        )
        return jsonify(result)

    @app.post("/api/mcp/files/preview")
    def mcp_preview_files():
        payload = request.get_json(silent=True) or {}
        directory = str(payload.get("directory", "")).strip()
        recursive = bool(payload.get("recursive", False))
        limit = int(payload.get("limit", 200))
        if not directory:
            return jsonify({"error": "Directory is required."}), 400

        mcp_fs: MCPFilesystemService = app.config["MCP_FILESYSTEM"]
        try:
            files = mcp_fs.list_candidate_files(directory, recursive=recursive, limit=limit)
        except (RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(
            {
                "directory": directory,
                "count": len(files),
                "files": files,
                "consent_required": True,
            }
        )

    @app.post("/api/mcp/files/ingest")
    def mcp_ingest_files():
        payload = request.get_json(silent=True) or {}
        confirmed = bool(payload.get("confirm", False))
        if not confirmed:
            return jsonify({"error": "Explicit confirmation is required before ingestion."}), 400

        raw_paths = payload.get("paths")
        paths = _parse_runtime_paths(raw_paths)
        if not paths:
            return jsonify({"error": "At least one file path is required."}), 400

        mcp_fs: MCPFilesystemService = app.config["MCP_FILESYSTEM"]
        chain: RAGChain = app.config["RAG_CHAIN"]
        settings: Settings = app.config["SETTINGS"]
        try:
            docs = mcp_fs.read_ingestion_documents(paths)
        except (RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        documents = [doc.text for doc in docs if doc.text.strip()]
        chunks = split_documents(
            documents,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if chunks:
            chain.index_documents(chunks)

        return jsonify(
            {
                "ingested_file_count": len(documents),
                "chunk_count": len(chunks),
                "ingested_paths": [doc.path for doc in docs],
            }
        )

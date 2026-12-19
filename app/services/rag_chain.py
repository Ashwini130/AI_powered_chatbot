from __future__ import annotations

from dataclasses import dataclass
import re

from app.services.embedder import BaseEmbedder
from app.services.firecrawl_search import FirecrawlSearchService
from app.services.llm import BaseLLM
from app.services.mcp_filesystem import MCPFilesystemService
from app.services.vector_store import BaseVectorStore
from app.template import build_prompt


@dataclass
class RAGChain:
    embedder: BaseEmbedder
    vector_store: BaseVectorStore
    llm: BaseLLM
    top_k: int = 4
    mcp_filesystem: MCPFilesystemService | None = None
    web_search: FirecrawlSearchService | None = None
    web_fallback_min_faiss_score: float = 0.55

    def index_documents(self, chunks: list[str]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed(chunks)
        self.vector_store.upsert(vectors=vectors, texts=chunks)

    @staticmethod
    def _lexical_score(question: str, text: str) -> float:
        stop_words = {"a", "an", "are", "is", "of", "the", "what", "which", "with"}
        query_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", question.lower())
            if token not in stop_words
        }
        if not query_tokens:
            return 0.0
        text_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        if not text_tokens:
            return 0.0
        overlap = len(query_tokens.intersection(text_tokens))
        return overlap / len(query_tokens)

    def _rerank_hits(self, hits: list[dict], question: str) -> list[dict]:
        def sort_key(item: dict) -> float:
            text = str(item.get("text", ""))
            semantic_score = float(item.get("score", 0.0))
            lexical_score = self._lexical_score(question, text)
            return semantic_score * 0.35 + lexical_score * 0.65

        return sorted(hits, key=sort_key, reverse=True)

    def retrieve(
        self,
        question: str,
        *,
        use_runtime_mcp: bool = False,
        runtime_paths: list[str] | None = None,
        use_web_search: bool = True,
        force_web_search: bool = False,
    ) -> dict:
        query_vector = self.embedder.embed_query([question])[0]
        faiss_hits = self.vector_store.query(vector=query_vector, top_k=max(self.top_k * 10, 50))
        normalized_faiss_hits = [
            {
                **item,
                "source_type": "faiss",
                "path": item.get("path"),
            }
            for item in faiss_hits
        ]

        # FAISS captures meaning well, but exact medical terms should still win
        # when a broad query has several semantically similar candidates.
        indexed_texts = getattr(self.vector_store, "texts", [])
        faiss_ids = {str(item.get("id")) for item in normalized_faiss_hits}
        for idx, text in enumerate(indexed_texts):
            lexical_score = self._lexical_score(question, str(text))
            if lexical_score >= 0.5 and str(idx) not in faiss_ids:
                normalized_faiss_hits.append(
                    {
                        "id": str(idx),
                        "score": lexical_score,
                        "text": text,
                        "source_type": "faiss",
                        "path": None,
                    }
                )

        runtime_hits: list[dict] = []
        if (
            use_runtime_mcp
            and runtime_paths
            and self.mcp_filesystem is not None
            and self.mcp_filesystem.is_available
        ):
            for doc in self.mcp_filesystem.read_runtime_documents(runtime_paths):
                score = self._lexical_score(question, doc.text)
                runtime_hits.append(
                    {
                        "id": f"mcp:{doc.path}",
                        "score": float(score),
                        "text": doc.text,
                        "source_type": "mcp_runtime",
                        "path": doc.path,
                    }
                )

        web_search_triggered = False
        web_search_used = False
        web_search_error: str | None = None
        web_hits: list[dict] = []
        top_faiss_score = float(normalized_faiss_hits[0].get("score", 0.0)) if normalized_faiss_hits else 0.0

        should_try_web = (
            use_web_search
            and self.web_search is not None
            and self.web_search.is_available
            and (force_web_search or not normalized_faiss_hits or top_faiss_score < self.web_fallback_min_faiss_score)
        )
        if should_try_web:
            web_search_triggered = True
            try:
                web_docs = self.web_search.search(question)
                for idx, doc in enumerate(web_docs):
                    score = self._lexical_score(question, doc.text)
                    web_hits.append(
                        {
                            "id": f"firecrawl:{idx}:{doc.url}",
                            "score": float(score),
                            "text": doc.text,
                            "source_type": "firecrawl",
                            "path": doc.url,
                            "title": doc.title,
                        }
                    )
                web_search_used = bool(web_hits)
            except RuntimeError as exc:
                web_search_error = str(exc)

        merged = normalized_faiss_hits + runtime_hits + web_hits
        merged = self._rerank_hits(merged, question)
        return {
            "hits": merged[: self.top_k],
            "web_search_triggered": web_search_triggered,
            "web_search_used": web_search_used,
            "web_search_error": web_search_error,
            "top_faiss_score": top_faiss_score,
        }

    def answer(
        self,
        question: str,
        *,
        use_runtime_mcp: bool = False,
        runtime_paths: list[str] | None = None,
        use_web_search: bool = True,
        force_web_search: bool = False,
    ) -> dict:
        retrieval = self.retrieve(
            question,
            use_runtime_mcp=use_runtime_mcp,
            runtime_paths=runtime_paths,
            use_web_search=use_web_search,
            force_web_search=force_web_search,
        )
        hits = retrieval["hits"]
        contexts = [item["text"] for item in hits if item.get("text")]
        prompt = build_prompt(question, contexts)
        answer = self.llm.generate(prompt=prompt, contexts=contexts, question=question)

        # Debug logging
        if not contexts:
            print(f"[WARN] No contexts retrieved for query: {question[:50]}...")
        else:
            top_score = hits[0].get("score", 0) if hits else 0
            print(f"[DEBUG] Retrieved {len(hits)} docs (top score: {top_score:.3f})")

        strategy = "faiss_only"
        has_faiss_hits = any(item.get("source_type") == "faiss" for item in hits)
        if retrieval["web_search_used"] and has_faiss_hits:
            strategy = "faiss_plus_web_fallback"
        elif retrieval["web_search_used"]:
            strategy = "web_only"

        return {
            "question": question,
            "answer": answer,
            "sources": hits,
            "runtime_mcp_used": bool(use_runtime_mcp and runtime_paths),
            "web_search_triggered": retrieval["web_search_triggered"],
            "web_search_used": retrieval["web_search_used"],
            "web_search_error": retrieval["web_search_error"],
            "top_faiss_score": retrieval["top_faiss_score"],
            "retrieval_strategy": strategy,
        }

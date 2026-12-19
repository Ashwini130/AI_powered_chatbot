from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from app.config import Settings

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional runtime dependency for PDF parsing
    PdfReader = None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class MCPDocument:
    path: str
    text: str


class MCPFilesystemService:
    def __init__(
        self,
        *,
        enabled: bool,
        allowed_roots: list[str],
        runtime_max_files: int,
        runtime_max_chars_per_file: int,
        ingestion_max_files: int,
        ingestion_max_chars_per_file: int,
    ):
        self.enabled = enabled
        self.allowed_roots = [Path(root).expanduser().resolve() for root in allowed_roots if root]
        self.runtime_max_files = runtime_max_files
        self.runtime_max_chars_per_file = runtime_max_chars_per_file
        self.ingestion_max_files = ingestion_max_files
        self.ingestion_max_chars_per_file = ingestion_max_chars_per_file

    @classmethod
    def from_settings(cls, settings: Settings) -> "MCPFilesystemService":
        return cls(
            enabled=settings.mcp_filesystem_enabled,
            allowed_roots=settings.mcp_allowed_roots,
            runtime_max_files=settings.mcp_runtime_max_files,
            runtime_max_chars_per_file=settings.mcp_runtime_max_chars_per_file,
            ingestion_max_files=settings.mcp_ingestion_max_files,
            ingestion_max_chars_per_file=settings.mcp_ingestion_max_chars_per_file,
        )

    @property
    def is_available(self) -> bool:
        return self.enabled and bool(self.allowed_roots)

    def _ensure_available(self) -> None:
        if not self.is_available:
            raise RuntimeError("Filesystem MCP is disabled or has no allowed roots configured.")

    def _resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = (Path.cwd() / candidate).resolve()
        else:
            candidate = candidate.resolve()
        if not any(_is_within(candidate, root) for root in self.allowed_roots):
            raise ValueError(f"Path is outside MCP allowed roots: {candidate}")
        return candidate

    def _read_text_file(self, path: Path, max_chars: int) -> str:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        return text[:max_chars].strip()

    def _read_pdf_file(self, path: Path, max_chars: int) -> str:
        if PdfReader is None:
            raise RuntimeError("pypdf is required to parse PDF files. Install dependencies first.")
        reader = PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(page_text)
            if sum(len(chunk) for chunk in pages) >= max_chars:
                break
        return "\n".join(pages)[:max_chars].strip()

    def _read_file(self, path: Path, max_chars: int) -> str:
        if path.suffix.lower() == ".txt":
            return self._read_text_file(path, max_chars)
        if path.suffix.lower() == ".pdf":
            return self._read_pdf_file(path, max_chars)
        raise ValueError(f"Unsupported file type for MCP ingestion: {path.suffix}")

    def _read_documents(
        self,
        paths: Iterable[str],
        *,
        max_files: int,
        max_chars_per_file: int,
    ) -> list[MCPDocument]:
        self._ensure_available()
        documents: list[MCPDocument] = []
        for raw in paths:
            if len(documents) >= max_files:
                break
            candidate = self._resolve_path(raw)
            if not candidate.exists() or candidate.is_dir():
                continue
            text = self._read_file(candidate, max_chars=max_chars_per_file)
            if text:
                documents.append(MCPDocument(path=str(candidate), text=text))
        return documents

    def read_runtime_documents(self, paths: list[str]) -> list[MCPDocument]:
        return self._read_documents(
            paths,
            max_files=self.runtime_max_files,
            max_chars_per_file=self.runtime_max_chars_per_file,
        )

    def read_ingestion_documents(self, paths: list[str]) -> list[MCPDocument]:
        return self._read_documents(
            paths,
            max_files=self.ingestion_max_files,
            max_chars_per_file=self.ingestion_max_chars_per_file,
        )

    def list_candidate_files(
        self,
        directory: str,
        *,
        recursive: bool,
        limit: int = 200,
    ) -> list[str]:
        self._ensure_available()
        root = self._resolve_path(directory)
        if not root.exists() or not root.is_dir():
            raise ValueError(f"Directory does not exist: {root}")
        files: list[Path] = []
        patterns = ("*.txt", "*.pdf")
        for pattern in patterns:
            matches = root.rglob(pattern) if recursive else root.glob(pattern)
            for match in matches:
                if len(files) >= limit:
                    break
                if match.is_file():
                    files.append(match.resolve())
        files = sorted(set(files))
        return [str(path) for path in files[:limit]]

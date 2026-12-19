from __future__ import annotations

import re
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional runtime dependency for PDF parsing
    PdfReader = None



def load_documents(data_dir: str) -> list[str]:
    root = Path(data_dir)
    if not root.exists():
        return []

    texts: list[str] = []
    for path in sorted(root.glob("*.pdf")):
        texts.extend(_load_pdf(path))
    for path in sorted(root.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            texts.append(text)
    return [t.strip() for t in texts if t and t.strip()]



def _load_pdf(path: Path) -> list[str]:
    if PdfReader is None:
        raise RuntimeError("pypdf is required to parse PDF files. Install dependencies first.")

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    return pages



def _sectionize_document(doc: str) -> list[str]:
    if not doc.strip():
        return []
    normalized = re.sub(r"\r\n?", "\n", doc)
    blocks = re.split(r"\n\s*\n+", normalized.strip())
    sections: list[str] = []
    for block in blocks:
        text = " ".join(block.split())
        if text:
            sections.append(text)
    return sections



def split_documents(documents: list[str], chunk_size: int = 350, chunk_overlap: int = 60) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    for doc in documents:
        for section in _sectionize_document(doc):
            section = " ".join(section.split())
            if len(section) <= chunk_size:
                if len(section) > 80:
                    chunks.append(section)
                continue
            for start in range(0, len(section), step):
                chunk = section[start : start + chunk_size]
                if len(chunk) > 80:
                    chunks.append(chunk)
    return chunks



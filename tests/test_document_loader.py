from app.services.document_loader import split_documents


def test_split_documents_creates_chunks():
    docs = ["A" * 2000]
    chunks = split_documents(docs, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 4
    assert all(len(chunk) <= 300 for chunk in chunks)


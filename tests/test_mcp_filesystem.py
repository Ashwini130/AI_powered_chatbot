import pytest

from app.services.mcp_filesystem import MCPFilesystemService


def test_mcp_list_candidate_files_respects_allowed_roots(tmp_path):
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    (allowed_root / "a.txt").write_text("alpha", encoding="utf-8")
    (allowed_root / "b.pdf").write_text("not a real pdf but only for listing", encoding="utf-8")
    outside_root = tmp_path / "outside"
    outside_root.mkdir()
    (outside_root / "x.txt").write_text("outside", encoding="utf-8")

    service = MCPFilesystemService(
        enabled=True,
        allowed_roots=[str(allowed_root)],
        runtime_max_files=3,
        runtime_max_chars_per_file=100,
        ingestion_max_files=40,
        ingestion_max_chars_per_file=1000,
    )

    files = service.list_candidate_files(str(allowed_root), recursive=False)
    assert len(files) == 2
    assert all(path.startswith(str(allowed_root)) for path in files)

    with pytest.raises(ValueError):
        service.list_candidate_files(str(outside_root), recursive=False)


def test_mcp_runtime_read_limits_count_and_chars(tmp_path):
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    first = allowed_root / "first.txt"
    second = allowed_root / "second.txt"
    first.write_text("A" * 120, encoding="utf-8")
    second.write_text("B" * 120, encoding="utf-8")

    service = MCPFilesystemService(
        enabled=True,
        allowed_roots=[str(allowed_root)],
        runtime_max_files=1,
        runtime_max_chars_per_file=25,
        ingestion_max_files=40,
        ingestion_max_chars_per_file=1000,
    )
    docs = service.read_runtime_documents([str(first), str(second)])
    assert len(docs) == 1
    assert docs[0].path == str(first.resolve())
    assert len(docs[0].text) == 25

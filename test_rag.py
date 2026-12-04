"""Test chunk overlap, idempotent upsert, grounded citations, and RAG edge cases."""

from __future__ import annotations

from pathlib import Path
from ingest import chunk_text, ingest_directory
from query import retrieve_context, synthesize_answer


def test_chunk_overlap_preserves_boundary():
    sample = " ".join(f"word{i}" for i in range(150))
    chunks = chunk_text(sample, chunk_size=200, overlap=40)
    assert len(chunks) >= 3
    assert any(tok in chunks[1] for tok in chunks[0].split()[-4:])


def test_chunk_text_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []
    assert chunk_text(None) == []  # type: ignore[arg-type]
    assert chunk_text("hello world", chunk_size=0) == []
    assert chunk_text("hello world", chunk_size=-5) == []
    assert chunk_text("short text", chunk_size=500, overlap=50) == ["short text"]
    assert len(chunk_text("a " * 60, chunk_size=30, overlap=50)) >= 2


def test_ingest_is_idempotent_and_handles_edge_dirs(tmp_path: Path):
    kb = Path(__file__).resolve().parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    first_count = ingest_directory(kb_dir=kb, db_dir=db)
    second_count = ingest_directory(kb_dir=kb, db_dir=db)
    assert first_count > 0
    assert first_count == second_count

    missing_count = ingest_directory(kb_dir=tmp_path / "missing_kb", db_dir=tmp_path / "empty_db")
    assert missing_count == 0

    custom_kb = tmp_path / "custom_kb"
    custom_kb.mkdir()
    (custom_kb / "empty.md").write_text("   \n  ", encoding="utf-8")
    (custom_kb / "ignored.json").write_text('{"k": "v"}', encoding="utf-8")
    (custom_kb / "note.txt").write_text("ESP32-S3 ADC1 GPIO1 supports thermistor polling.", encoding="utf-8")
    assert ingest_directory(kb_dir=str(custom_kb), db_dir=str(tmp_path / "str_db")) == 1


def test_retrieval_hits_irf540n_and_cites_source(tmp_path: Path):
    kb = Path(__file__).resolve().parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    ingest_directory(kb_dir=kb, db_dir=db)

    hits = retrieve_context("What is the maximum drain-source voltage Vds of IRF540N MOSFET?", db_dir=db, top_k=3)
    assert hits, "Expected at least one semantic match"
    assert hits[0]["source"] == "irf540n_mosfet.md"
    assert "100 V" in hits[0]["text"]

    ans = synthesize_answer("What is max Vds of IRF540N?", hits, mock_llm=True)
    assert "[irf540n_mosfet.md]" in ans


def test_retrieve_and_synthesize_edge_cases(tmp_path: Path):
    kb = Path(__file__).resolve().parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    ingest_directory(kb_dir=kb, db_dir=db)

    assert retrieve_context("", db_dir=db) == []
    assert retrieve_context("   ", db_dir=db) == []
    assert retrieve_context(None, db_dir=db) == []  # type: ignore[arg-type]
    assert retrieve_context("IRF540N Vds", db_dir=db, top_k=0) == []
    assert retrieve_context("IRF540N Vds", db_dir=db, top_k=-2) == []
    assert retrieve_context("IRF540N Vds", db_dir=db, max_distance=-0.1) == []
    assert retrieve_context("IRF540N Vds", db_dir=db, max_distance=float("nan")) == []
    assert retrieve_context("IRF540N Vds", db_dir=tmp_path / "nonexistent_db") == []

    no_evidence = synthesize_answer("What is IRF540N Vds?", [], mock_llm=True)
    assert "Insufficient evidence" in no_evidence
    assert "Insufficient evidence" in synthesize_answer("Q", ["bad"], mock_llm=True)  # type: ignore[list-item]

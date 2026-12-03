"""Capstone 3 (Research): Test path recovery, Pareto frontier, BibTeX export, and hardening."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_3_research.agent import run_agent
from capstone_3_research.tools import (
    TOOL_REGISTRY,
    TOOL_SCHEMAS,
    export_bibtex_summary,
    find_pareto_frontier,
    list_dir,
    read_papers,
    write_report,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Synthesize edge ECE literature benchmarks and flag production studies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "research_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text('[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]', encoding="utf-8")
    res = read_papers(tmp_path, "data/nan_paper.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


def test_tool_registry_includes_day4_extensions():
    assert "find_pareto_frontier" in TOOL_REGISTRY
    assert "export_bibtex_summary" in TOOL_REGISTRY
    assert callable(TOOL_REGISTRY["find_pareto_frontier"])
    assert callable(TOOL_REGISTRY["export_bibtex_summary"])
    assert set(TOOL_REGISTRY.keys()) == set(TOOL_SCHEMAS.keys())


def test_find_pareto_frontier_dominance_ties_and_invalid_metrics(tmp_path: Path):
    records = [
        {"paper_id": "P_FAST", "latency_ms": 5.0, "f1_score": 0.85},
        {"paper_id": "P_BALANCED_1", "latency_ms": 12.0, "f1_score": 0.92},
        {"paper_id": "P_BALANCED_TIE", "latency_ms": 12.0, "f1_score": 0.92},
        {"paper_id": "P_DOMINATED_SAME_LAT", "latency_ms": 12.0, "f1_score": 0.88},
        {"paper_id": "P_DOMINATED_WORSE_BOTH", "latency_ms": 20.0, "f1_score": 0.90},
        {"paper_id": "P_HIGH_F1", "latency_ms": 25.0, "f1_score": 0.97},
        {"paper_id": "P_NAN_STR", "latency_ms": "NaN", "f1_score": 0.99},
        {"paper_id": "P_NAN_FLOAT", "latency_ms": float("nan"), "f1_score": 0.99},
        {"paper_id": "P_INF", "latency_ms": 1.0, "f1_score": float("inf")},
        {"paper_id": "P_NULL", "latency_ms": None, "f1_score": 0.95},
        {"paper_id": "P_BOOL", "latency_ms": True, "f1_score": 0.95},
        {"paper_id": "P_NEG_LAT", "latency_ms": -2.0, "f1_score": 0.99},
        {"paper_id": "P_OOR_F1", "latency_ms": 1.0, "f1_score": 1.25},
        "not_a_dict",
    ]
    res = find_pareto_frontier(tmp_path, records)
    assert res["ok"] is True
    assert res["frontier_ids"] == ["P_FAST", "P_BALANCED_1", "P_BALANCED_TIE", "P_HIGH_F1"]
    assert res["evaluated"] == 6
    assert len(res["skipped"]) == 8

    empty_res = find_pareto_frontier(tmp_path, [])
    assert empty_res["ok"] is True
    assert empty_res["frontier"] == []
    assert empty_res["evaluated"] == 0

    for bad_input in (None, "NaN", float("nan"), {"paper_id": "X"}, 42):
        bad_res = find_pareto_frontier(tmp_path, bad_input)  # type: ignore[arg-type]
        assert bad_res["ok"] is False
        assert bad_res["error"] == "SchemaError"


def test_export_bibtex_summary_formatting_and_out_sandboxing(tmp_path: Path):
    qualified = [
        {
            "paper_id": "ECE-2025-101",
            "title": "Edge Quantized LoRa Anomaly Detector",
            "authors": "A. Rao and M. Chen",
            "year": 2025,
            "venue": "IEEE Transactions on Industrial Informatics",
            "latency_ms": 14.2,
            "f1_score": 0.94,
        },
        {
            "paper_id": "ECE-2025-103",
            "title": "Closed-Loop Self-Healing Silicon Verifier",
            "authors": ["L. Alvarez", "K. Nair"],
            "year": 2025,
            "venue": "IEEE/ACM Design Automation Conference (DAC)",
            "latency_ms": 22.8,
            "f1_score": 0.96,
            "sram_kb": 196,
            "power_mw": 64.0,
        },
    ]
    res = export_bibtex_summary(tmp_path, qualified, "out/references.bib")
    assert res["ok"] is True
    assert res["entries_exported"] == 2
    assert res["citation_keys"] == ["ECE-2025-101", "ECE-2025-103"]

    bib_text = (tmp_path / "out" / "references.bib").read_text(encoding="utf-8")
    assert "@article{ECE-2025-101," in bib_text
    assert "journal = {IEEE Transactions on Industrial Informatics}," in bib_text
    assert "@inproceedings{ECE-2025-103," in bib_text
    assert "booktitle = {IEEE/ACM Design Automation Conference (DAC)}," in bib_text
    assert "author = {L. Alvarez and K. Nair}," in bib_text
    assert "latency_ms=22.80, f1_score=0.960, sram_kb=196, power_mw=64.0" in bib_text

    # Reject paths outside out/, traversals, and invalid inputs
    for bad_path in ("../../evil.bib", "out/../../evil.bib", "../evil.bib", "data/evil.bib", "root_level.bib", "NaN", str(tmp_path / "out" / "abs.bib"), "out", None, float("nan")):
        bad_res = export_bibtex_summary(tmp_path, qualified, bad_path)  # type: ignore[arg-type]
        assert bad_res["ok"] is False

    for bad_records in (None, "NaN", float("nan"), {"not": "list"}, 123):
        bad_rec_res = export_bibtex_summary(tmp_path, bad_records, "out/bad.bib")  # type: ignore[arg-type]
        assert bad_rec_res["ok"] is False
        assert bad_rec_res["error"] == "SchemaError"

    nested = export_bibtex_summary(tmp_path, qualified + ["malformed_entry"], "out/sub/nested.bib")  # type: ignore[list-item]
    assert nested["ok"] is True
    assert nested["entries_exported"] == 2
    assert len(nested["skipped"]) == 1
    assert (tmp_path / "out" / "sub" / "nested.bib").is_file()


def test_hardening_read_papers_list_dir_and_write_report(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # read_papers: wrong root JSON types, null, NaN, malformed JSON, row-level NaN/"NaN"
    for fname, payload in [
        ("null_root.json", "null"),
        ("nan_str_root.json", '"NaN"'),
        ("nan_lit_root.json", "NaN"),
        ("dict_root.json", '{"paper_id": "P1"}'),
        ("int_root.json", "123"),
        ("broken.json", "{not valid json"),
    ]:
        (data_dir / fname).write_text(payload, encoding="utf-8")
        res = read_papers(tmp_path, f"data/{fname}")
        assert res["ok"] is False

    (data_dir / "mixed.json").write_text(
        json.dumps(
            [
                {"paper_id": "GOOD", "latency_ms": 10.0, "f1_score": 0.9},
                {"paper_id": "BAD_STR_NAN", "latency_ms": "NaN", "f1_score": 0.9},
                {"paper_id": "BAD_NULL", "latency_ms": 10.0, "f1_score": None},
                {"paper_id": "BAD_MISSING", "latency_ms": 10.0},
                {"paper_id": "BAD_BOOL", "latency_ms": False, "f1_score": 0.9},
                {"paper_id": "BAD_NEG_LAT", "latency_ms": -1.5, "f1_score": 0.9},
                {"paper_id": "BAD_OOR_F1", "latency_ms": 10.0, "f1_score": 1.4},
                {"paper_id": ""},
            ]
        ),
        encoding="utf-8",
    )
    mixed = read_papers(tmp_path, "data/mixed.json")
    assert mixed["ok"] is True
    assert len(mixed["records"]) == 1
    assert len(mixed["quarantined"]) == 7

    for bad_fp in ("../../etc/passwd", "../outside.json", None, float("nan"), ""):
        res = read_papers(tmp_path, bad_fp)  # type: ignore[arg-type]
        assert res["ok"] is False

    # list_dir hardening
    for bad_dir in ("../../", "../", str(tmp_path), "NaN", None, float("nan"), ""):
        res = list_dir(tmp_path, bad_dir)  # type: ignore[arg-type]
        assert res["ok"] is False

    assert list_dir(tmp_path, ".")["ok"] is True

    # write_report hardening (strictly inside workdir/out/)
    for bad_fp in ("../../escape.md", "out/../../escape.md", "../escape.md", "root.md", "data/escape.md", "NaN", "out", str(tmp_path / "abs.md"), None, float("nan"), ""):
        res = write_report(tmp_path, bad_fp, "hello")  # type: ignore[arg-type]
        assert res["ok"] is False

    for bad_content in (None, float("nan"), 123, ["not", "str"]):
        res = write_report(tmp_path, "out/bad.md", bad_content)  # type: ignore[arg-type]
        assert res["ok"] is False

    ok_write = write_report(tmp_path, "out/good.md", "# Good\n")
    assert ok_write["ok"] is True
    assert (tmp_path / "out" / "good.md").read_text(encoding="utf-8") == "# Good\n"


def test_real_dataset_bad_row_isolation_and_pareto_filtering(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    papers = read_papers(tmp_path, "data/paper_abstracts.json")
    assert papers["ok"] is True
    quarantined_ids = {row["paper_id"] for row in papers["quarantined"]}
    assert quarantined_ids == {"ECE-2025-116", "ECE-2025-117"}

    pareto = find_pareto_frontier(tmp_path, papers["records"])
    assert pareto["ok"] is True
    frontier_ids = set(pareto["frontier_ids"])
    for dominated_id in ("ECE-2025-102", "ECE-2025-106", "ECE-2025-109", "ECE-2025-111", "ECE-2025-113"):
        assert dominated_id not in frontier_ids
    for optimal_id in ("ECE-2025-108", "ECE-2025-104", "ECE-2025-114", "ECE-2025-105", "ECE-2025-112", "ECE-2025-101", "ECE-2025-103", "ECE-2025-107"):
        assert optimal_id in frontier_ids

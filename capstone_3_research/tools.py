"""Capstone 3 (Research): Six sandboxed paper benchmark, Pareto, and BibTeX tools."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
import chromadb

_CONFERENCE_MARKERS = (
    "proc",
    "conf",
    "symp",
    "workshop",
    "dac",
    "iccad",
    "mlsys",
    "sensys",
    "edgesys",
    "tinyml",
    "icml",
    "neurips",
    "iclr",
    "cvpr",
)


def _resolve_safe(
    workdir: Path,
    rel_path: str,
    *,
    allow_root: bool = False,
    subdir: str | None = None,
) -> Path:
    """Resolve a relative path safely inside workdir (or a required subdirectory)."""
    if not isinstance(rel_path, str):
        raise TypeError("Path must be a string.")
    cleaned = rel_path.strip()
    if not cleaned or "\x00" in cleaned:
        raise ValueError("Path must be a non-empty string without null bytes.")
    if Path(cleaned).is_absolute():
        raise PermissionError("Absolute paths are not allowed.")

    root = workdir.resolve()
    target = (root / cleaned).resolve()
    if subdir is not None:
        sub_root = (root / subdir).resolve()
        if sub_root not in target.parents:
            raise PermissionError(f"Path '{rel_path}' must stay strictly inside '{subdir}/'.")
        return target

    in_workspace = (target == root or root in target.parents) if allow_root else (root in target.parents)
    if not in_workspace:
        raise PermissionError("Path escapes workspace.")
    return target


def _is_finite_number(val: object) -> bool:
    """Return True for non-boolean finite int/float values."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _validate_paper_metrics(row: dict) -> str | None:
    """Return a quarantine reason if required or optional metrics are invalid/out of range."""
    lat = row.get("latency_ms")
    f1 = row.get("f1_score")
    if not (_is_finite_number(lat) and _is_finite_number(f1)):
        return "NaN_or_non_numeric"
    if float(lat) < 0.0 or not (0.0 <= float(f1) <= 1.0):
        return "out_of_range"
    for field in ("sram_kb", "power_mw"):
        if field in row and row[field] is not None:
            if not _is_finite_number(row[field]):
                return "NaN_or_non_numeric"
            if float(row[field]) < 0.0:
                return "out_of_range"
    return None


def _sanitize_bib_value(val: object) -> str:
    """Normalize text for safe inclusion inside BibTeX braced fields."""
    text = " ".join(str(val).split())
    return text.replace("{", "(").replace("}", ")")


def _format_bibtex_entry(record: dict, fallback_idx: int) -> tuple[str, str]:
    """Format a single paper record into a (citation_key, bibtex_entry) pair."""
    raw_id = record.get("paper_id") or f"paper_{fallback_idx}"
    key = re.sub(r"[^A-Za-z0-9_:-]", "_", str(raw_id).strip()) or f"paper_{fallback_idx}"
    venue = str(record.get("venue") or "Edge AI Technical Report").strip()
    is_conf = record.get("entry_type") == "inproceedings" or any(
        marker in venue.lower() for marker in _CONFERENCE_MARKERS
    )
    entry_type = "inproceedings" if is_conf else "article"
    venue_field = "booktitle" if is_conf else "journal"

    authors_raw = record.get("authors")
    if isinstance(authors_raw, list):
        authors = " and ".join(str(a).strip() for a in authors_raw if str(a).strip()) or "Unknown Authors"
    elif isinstance(authors_raw, str) and authors_raw.strip():
        authors = authors_raw.strip()
    else:
        authors = "Unknown Authors"

    year_val = record.get("year")
    if not isinstance(year_val, int) or isinstance(year_val, bool):
        m = re.search(r"(19|20)\d{2}", str(raw_id))
        year_val = m.group(0) if m else "2025"

    metrics_parts = []
    if _is_finite_number(record.get("latency_ms")):
        metrics_parts.append(f"latency_ms={float(record['latency_ms']):.2f}")
    if _is_finite_number(record.get("f1_score")):
        metrics_parts.append(f"f1_score={float(record['f1_score']):.3f}")
    if _is_finite_number(record.get("sram_kb")):
        metrics_parts.append(f"sram_kb={float(record['sram_kb']):.0f}")
    if _is_finite_number(record.get("power_mw")):
        metrics_parts.append(f"power_mw={float(record['power_mw']):.1f}")
    note = f"paper_id={raw_id}" + (f"; {', '.join(metrics_parts)}" if metrics_parts else "")

    title = _sanitize_bib_value(record.get("title") or f"Untitled Study ({raw_id})")
    lines = [
        f"@{entry_type}{{{key},",
        f"  title = {{{title}}},",
        f"  author = {{{_sanitize_bib_value(authors)}}},",
        f"  {venue_field} = {{{_sanitize_bib_value(venue)}}},",
        f"  year = {{{_sanitize_bib_value(year_val)}}},",
        f"  note = {{{_sanitize_bib_value(note)}}}",
        "}",
    ]
    return key, "\n".join(lines)


def list_dir(workdir: Path, directory: str = ".") -> dict:
    """List files and subdirectories inside workdir safely."""
    try:
        target = _resolve_safe(workdir, directory, allow_root=True)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict:
    """Read a JSON array of paper records, quarantining invalid or NaN/null rows."""
    try:
        target = _resolve_safe(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or not isinstance(row.get("paper_id"), str) or not row["paper_id"].strip():
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            reason = _validate_paper_metrics(row)
            if reason is not None:
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": reason})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_standards(workdir: Path, query_text: str) -> dict:
    """Query indexed benchmark guidelines stored in local ChromaDB."""
    try:
        if not isinstance(query_text, str):
            return {"ok": False, "error": "TypeError", "detail": "query_text must be a string."}
        if not query_text.strip():
            return {"ok": True, "hits": []}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(2, col.count()), include=["documents", "distances"])
        return {
            "ok": True,
            "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])],
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    """Write a Markdown or text report strictly inside workdir/out/."""
    try:
        target = _resolve_safe(workdir, filepath, subdir="out")
        if not isinstance(content, str):
            return {"ok": False, "error": "TypeError", "detail": "Report content must be a string."}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def find_pareto_frontier(workdir: Path, records: list[dict]) -> dict:
    """Compute the Pareto-optimal frontier minimizing latency_ms and maximizing f1_score."""
    try:
        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected a list of paper records."}

        valid: list[dict] = []
        skipped: list[dict] = []
        for idx, row in enumerate(records):
            if not isinstance(row, dict):
                skipped.append({"index": idx, "reason": "malformed_row"})
                continue
            reason = _validate_paper_metrics(row)
            if reason is not None:
                skipped.append({"index": idx, "paper_id": row.get("paper_id"), "reason": reason})
                continue
            valid.append(row)

        frontier: list[dict] = []
        for i, cand in enumerate(valid):
            c_lat = float(cand["latency_ms"])
            c_f1 = float(cand["f1_score"])
            dominated = any(
                j != i
                and float(other["latency_ms"]) <= c_lat
                and float(other["f1_score"]) >= c_f1
                and (float(other["latency_ms"]) < c_lat or float(other["f1_score"]) > c_f1)
                for j, other in enumerate(valid)
            )
            if not dominated:
                frontier.append(cand)

        frontier.sort(key=lambda r: (float(r["latency_ms"]), -float(r["f1_score"])))
        return {
            "ok": True,
            "frontier": frontier,
            "frontier_ids": [r.get("paper_id") for r in frontier if r.get("paper_id") is not None],
            "evaluated": len(valid),
            "skipped": skipped,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def export_bibtex_summary(
    workdir: Path,
    qualified_records: list[dict],
    filepath: str = "out/references.bib",
) -> dict:
    """Generate BibTeX citation entries from qualified_records strictly inside workdir/out/."""
    try:
        target = _resolve_safe(workdir, filepath, subdir="out")
        if not isinstance(qualified_records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected a list of qualified paper records."}

        entries: list[str] = []
        keys: list[str] = []
        skipped: list[dict] = []
        for idx, row in enumerate(qualified_records):
            if not isinstance(row, dict):
                skipped.append({"index": idx, "reason": "malformed_row"})
                continue
            key, bib_entry = _format_bibtex_entry(row, idx)
            keys.append(key)
            entries.append(bib_entry)

        bib_text = ("\n\n".join(entries) + "\n") if entries else "% No qualified records to export.\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(bib_text, encoding="utf-8")
        return {
            "ok": True,
            "filepath": filepath,
            "entries_exported": len(entries),
            "citation_keys": keys,
            "skipped": skipped,
            "bytes_written": len(bib_text.encode("utf-8")),
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "find_pareto_frontier": find_pareto_frontier,
    "export_bibtex_summary": export_bibtex_summary,
}

TOOL_SCHEMAS = {
    "list_dir": {
        "description": "List files and directories inside the workspace.",
        "args": {"directory": "Relative directory path inside workspace (default '.')."},
    },
    "read_papers": {
        "description": "Read a JSON array of paper records and quarantine NaN/null/malformed entries.",
        "args": {"filepath": "Relative path to the JSON paper abstracts file."},
    },
    "query_standards": {
        "description": "Query indexed ECE and TinyML benchmark guidelines from ChromaDB.",
        "args": {"query_text": "Natural-language query string for benchmark thresholds."},
    },
    "write_report": {
        "description": "Write a Markdown or text synthesis report strictly inside workdir/out/.",
        "args": {"filepath": "Relative output file path under out/ (e.g. 'out/research_report.md').", "content": "Report text content."},
    },
    "find_pareto_frontier": {
        "description": "Filter paper records to the non-dominated Pareto frontier minimizing latency_ms and maximizing f1_score.",
        "args": {"records": "List of paper record dicts containing latency_ms and f1_score."},
    },
    "export_bibtex_summary": {
        "description": "Generate valid @article/@inproceedings BibTeX entries strictly inside workdir/out/.",
        "args": {
            "qualified_records": "List of qualified paper record dicts.",
            "filepath": "Relative output .bib path under out/ (e.g. 'out/references.bib').",
        },
    },
}

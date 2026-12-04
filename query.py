"""Retrieve matching ECE chunks from ChromaDB and synthesize cited replies."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
import chromadb
import requests
from dotenv import load_dotenv

DEFAULT_DB_DIR = Path(__file__).resolve().parent / "chroma_db"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def retrieve_context(
    question: str,
    db_dir: Path | str = DEFAULT_DB_DIR,
    top_k: int = 3,
    max_distance: float = 1.65,
    collection_name: str = "ece_knowledge",
) -> list[dict]:
    """Query ChromaDB and return chunks within max_distance, ordered by relevance."""
    if not isinstance(question, str) or not question.strip():
        return []
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        return []
    if not isinstance(max_distance, (int, float)) or isinstance(max_distance, bool):
        return []
    max_dist = float(max_distance)
    if not math.isfinite(max_dist) or max_dist < 0.0:
        return []

    db_path = Path(db_dir)
    if not db_path.exists():
        return []

    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(collection_name)
    count = collection.count()
    if count == 0:
        return []

    res = collection.query(
        query_texts=[question],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    hits: list[dict] = []
    for doc, meta, dist in zip(docs, metas, dists):
        d_val = float(dist)
        if math.isfinite(d_val) and d_val <= max_dist:
            source = meta.get("source", "unknown") if isinstance(meta, dict) else "unknown"
            hits.append({"source": source, "distance": round(d_val, 4), "text": doc})
    hits.sort(key=lambda item: item["distance"])
    return hits


def synthesize_answer(question: str, chunks: list[dict], mock_llm: bool = False) -> str:
    """Write a cited answer using only retrieved text chunks."""
    if not isinstance(question, str) or not question.strip() or not isinstance(chunks, list):
        return "Insufficient evidence in the indexed knowledge base to answer that question."

    valid_chunks = [c for c in chunks if isinstance(c, dict) and str(c.get("text", "")).strip()]
    if not valid_chunks:
        return "Insufficient evidence in the indexed knowledge base to answer that question."

    context_block = "\n\n".join(
        f"[{c.get('source', 'unknown')}] (dist={c.get('distance', 0.0)}): {c.get('text', '')}"
        for c in valid_chunks
    )
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()

    if mock_llm or not api_key or api_key == "gsk_replace_with_your_real_key":
        top = valid_chunks[0]
        return f"Grounded Answer (from [{top.get('source', 'unknown')}], dist={top.get('distance', 0.0)}):\n{top.get('text', '')}"

    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly using the provided technical context. "
                    "Cite the source filename in brackets, e.g. [irf540n_mosfet.md]. "
                    "If context is missing, say 'Insufficient evidence'."
                ),
            },
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
        ],
        "temperature": 0.1,
        "max_tokens": 350,
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"

    resp = None
    for attempt in range(4):
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=25,
        )
        if resp.status_code != 429 or attempt == 3:
            break
        wait_s = min(float(resp.headers.get("Retry-After", 4 * (attempt + 1))), 25.0)
        time.sleep(wait_s)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Query ECE Vector RAG pipeline.")
    parser.add_argument("question", type=str)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    chunks = retrieve_context(args.question, db_dir=args.db_dir, top_k=args.top_k)
    print(f"Retrieved {len(chunks)} chunks:")
    for c in chunks:
        print(f" - [{c['source']}] dist={c['distance']}")
    print("\n" + synthesize_answer(args.question, chunks, mock_llm=args.mock_llm))


if __name__ == "__main__":
    main()

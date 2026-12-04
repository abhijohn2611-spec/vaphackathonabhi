"""Split markdown/text knowledge docs into overlapping chunks and upsert into ChromaDB."""

from __future__ import annotations

import argparse
from pathlib import Path
import chromadb

DEFAULT_KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
DEFAULT_DB_DIR = Path(__file__).resolve().parent / "chroma_db"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping character chunks safely."""
    if not isinstance(text, str):
        return []
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        return []
    clean = " ".join(text.split())
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    safe_overlap = overlap if (isinstance(overlap, int) and not isinstance(overlap, bool) and overlap > 0) else 0
    step = max(1, chunk_size - safe_overlap)
    chunks: list[str] = []
    for start in range(0, len(clean), step):
        piece = clean[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(clean):
            break
    return chunks


def ingest_directory(
    kb_dir: Path | str = DEFAULT_KB_DIR,
    db_dir: Path | str = DEFAULT_DB_DIR,
    collection_name: str = "ece_knowledge",
    chunk_size: int = 500,
    overlap: int = 50,
) -> int:
    """Save .md and .txt files into ChromaDB with idempotent upsert."""
    kb_path = Path(kb_dir)
    db_path = Path(db_dir)
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(collection_name)

    if not kb_path.is_dir():
        return collection.count()

    docs, ids, metas = [], [], []
    for path in sorted(kb_path.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            docs.append(chunk)
            ids.append(f"{path.name}::chunk_{idx}")
            metas.append({"source": path.name, "chunk_index": idx})

    if docs:
        collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ECE knowledge base into ChromaDB.")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    args = parser.parse_args()

    total = ingest_directory(args.kb_dir, args.db_dir)
    print(f"Ingestion complete. Collection 'ece_knowledge' now holds {total} chunks.")


if __name__ == "__main__":
    main()

import json
import threading
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from config import INDEX_DIR
from indexer.chunker import Chunk


class VectorStore:
    """FAISS-backed vector store with chunk metadata."""

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)  # Inner product (cosine on normalized vecs)
        self._metadata: dict[int, dict] = {}
        self._next_id = 0
        self._lock = threading.Lock()

    @property
    def total_chunks(self) -> int:
        with self._lock:
            return self._index.ntotal

    def add(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        """Add embeddings with associated chunk metadata."""
        if len(embeddings) == 0:
            return

        # L2-normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        with self._lock:
            start_id = self._next_id
            self._index.add(embeddings)
            for i, chunk in enumerate(chunks):
                self._metadata[start_id + i] = asdict(chunk)
            self._next_id = start_id + len(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[dict, float]]:
        """Search for similar chunks. Returns list of (metadata, score)."""
        faiss.normalize_L2(query_embedding)

        with self._lock:
            if self._index.ntotal == 0:
                return []
            k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(query_embedding, k)

        results: list[tuple[dict, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self._metadata.get(int(idx))
            if meta is not None:
                results.append((meta, float(score)))

        return results

    def remove_by_file(self, file_path: str) -> int:
        """Remove all chunks from a specific file. Returns count removed.

        Since FAISS IndexFlat doesn't support removal, we rebuild the index
        excluding the target file's vectors.
        """
        with self._lock:
            keep_ids = [
                vid for vid, meta in self._metadata.items()
                if meta["file_path"] != file_path
            ]

            if len(keep_ids) == len(self._metadata):
                return 0

            removed = len(self._metadata) - len(keep_ids)

            if not keep_ids:
                self._index = faiss.IndexFlatIP(self._dimension)
                self._metadata = {}
                self._next_id = 0
                return removed

            # Reconstruct vectors for kept entries
            vectors = np.vstack([
                self._index.reconstruct(vid) for vid in keep_ids
            ])
            kept_meta = {i: self._metadata[old_id] for i, old_id in enumerate(keep_ids)}

            self._index = faiss.IndexFlatIP(self._dimension)
            self._index.add(vectors)
            self._metadata = kept_meta
            self._next_id = len(kept_meta)

            return removed

    def save(self, directory: Path | None = None) -> None:
        """Persist FAISS index and metadata to disk."""
        save_dir = directory or INDEX_DIR
        save_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            faiss.write_index(self._index, str(save_dir / "index.faiss"))
            meta_path = save_dir / "metadata.json"
            meta_path.write_text(
                json.dumps({"next_id": self._next_id, "metadata": {str(k): v for k, v in self._metadata.items()}}),
                encoding="utf-8",
            )

    def load(self, directory: Path | None = None) -> bool:
        """Load FAISS index and metadata from disk. Returns True if loaded."""
        load_dir = directory or INDEX_DIR
        index_path = load_dir / "index.faiss"
        meta_path = load_dir / "metadata.json"

        if not index_path.exists() or not meta_path.exists():
            return False

        with self._lock:
            self._index = faiss.read_index(str(index_path))
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            self._next_id = raw["next_id"]
            self._metadata = {int(k): v for k, v in raw["metadata"].items()}

        return True

    def clear(self) -> None:
        """Reset the store to empty."""
        with self._lock:
            self._index = faiss.IndexFlatIP(self._dimension)
            self._metadata = {}
            self._next_id = 0

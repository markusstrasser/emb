"""Numpy-backed embedding cache for incremental updates.

Two files on disk:
  cache_dir/index.json  -- {hash: row_index, ...} + metadata
  cache_dir/vectors.npy -- float32 array (N, dim)
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime


def _open_vectors(path: Path) -> np.ndarray:
    """The cache's vectors, memory-mapped read-only when they are float32: file-backed pages
    the OS can drop under memory pressure, where a loaded copy (1.55 GB in frontier) had to
    be swapped out. An empty or other-typed file is read whole."""
    vectors = np.load(path, mmap_mode="r")
    if vectors.dtype == np.float32 and len(vectors):
        return vectors
    return np.asarray(np.load(path), dtype=np.float32)


class EmbeddingCache:
    def __init__(self, dim: int):
        self.dim = dim
        self.hash_to_idx: Dict[str, int] = {}
        self._vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._overflow: List[np.ndarray] = []  # pending rows not yet in _vectors

    def __len__(self):
        return len(self.hash_to_idx)

    def __contains__(self, content_hash: str):
        return content_hash in self.hash_to_idx

    def _consolidate(self):
        """Merge overflow rows into main array."""
        if not self._overflow:
            return
        parts = [self._vectors] + self._overflow if len(self._vectors) > 0 else self._overflow
        self._vectors = np.concatenate(parts, dtype=np.float32)
        self._overflow.clear()

    def get(self, content_hash: str) -> Optional[List[float]]:
        idx = self.hash_to_idx.get(content_hash)
        if idx is None:
            return None
        total_main = len(self._vectors)
        if idx < total_main:
            return self._vectors[idx].tolist()
        # In overflow
        overflow_idx = idx - total_main
        offset = 0
        for arr in self._overflow:
            if overflow_idx < offset + len(arr):
                return arr[overflow_idx - offset].tolist()
            offset += len(arr)
        return None

    def put(self, content_hash: str, embedding):
        if content_hash in self.hash_to_idx:
            return
        idx = len(self._vectors) + sum(len(a) for a in self._overflow)
        vec = np.array(embedding, dtype=np.float32).reshape(1, -1)
        self._overflow.append(vec)
        self.hash_to_idx[content_hash] = idx

    def save(self, cache_dir: Path):
        """Write cache to disk."""
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        # A new file renamed over the old one, filled block by block: the vectors are mapped
        # from the old file (load), which truncating it in place would break, and joining them
        # with the new rows first held the whole cache in memory once more (1.55 GB in frontier).
        # The vectors go first: an index that names fewer rows than the file is still valid.
        rows = len(self._vectors) + sum(len(a) for a in self._overflow)
        path = cache_dir / "vectors.npy"
        tmp = cache_dir / "vectors.npy.tmp"
        if rows == 0:  # numpy maps no empty array
            with open(tmp, "wb") as f:
                np.save(f, np.empty((0, self.dim), dtype=np.float32))
        else:
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(rows, self.dim))
            at = 0
            for part in [self._vectors, *self._overflow]:
                for i in range(0, len(part), 65536):
                    block = part[i:i + 65536]
                    out[at:at + len(block)] = block
                    at += len(block)
            out.flush()
            del out
        os.replace(tmp, path)
        self._vectors = _open_vectors(path)
        self._overflow.clear()

        tmp_index = cache_dir / "index.json.tmp"
        with open(tmp_index, "w") as f:
            json.dump(
                {
                    "dim": self.dim,
                    "count": len(self.hash_to_idx),
                    "updated_at": datetime.now().isoformat(),
                    "hashes": self.hash_to_idx,
                },
                f,
            )
        os.replace(tmp_index, cache_dir / "index.json")

    @classmethod
    def load(cls, cache_dir: Path, dim: int) -> "EmbeddingCache":
        """Load cache from disk. Returns empty cache if files don't exist or dim mismatches."""
        cache = cls(dim=dim)
        cache_dir = Path(cache_dir)

        idx_path = cache_dir / "index.json"
        vec_path = cache_dir / "vectors.npy"

        if not idx_path.exists() or not vec_path.exists():
            return cache

        try:
            with open(idx_path, "r") as f:
                idx_data = json.load(f)

            cached_dim = idx_data.get("dim")
            if cached_dim is not None and cached_dim != dim:
                import sys
                print(
                    f"  Warning: cache dim={cached_dim} != model dim={dim}. "
                    f"Ignoring stale cache (re-embedding all).",
                    file=sys.stderr,
                )
                return cache

            cache._vectors = _open_vectors(vec_path)
            cache.hash_to_idx = {
                h: int(i) for h, i in idx_data["hashes"].items()
            }
        except Exception:
            pass

        return cache

"""
PokéScanner — FAISS Search (Stage 3b of Recognition Pipeline)

Nearest-neighbor search over CLIP embeddings using FAISS GPU index.
Returns top-K most similar cards with cosine similarity scores.
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class MatchResult:
    """A single card match result."""
    card_id: str
    score: float          # Cosine similarity (0-1, higher = better match)
    rank: int
    embedding_index: int


class FAISSSearch:
    """GPU-accelerated nearest-neighbor search over card embeddings."""

    def __init__(self, embeddings_dir: Optional[Path] = None, use_gpu: bool = True):
        import faiss

        embeddings_dir = embeddings_dir or (PROJECT_ROOT / "data" / "embeddings")

        # Load card ID index
        with open(embeddings_dir / "card_id_index.json", "r") as f:
            self.card_ids = json.load(f)

        # Load FAISS index
        index_path = embeddings_dir / "faiss_index.bin"
        self.index = faiss.read_index(str(index_path))

        # Move to GPU if available
        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            res.setTempMemory(64 * 1024 * 1024)  # 64MB temp memory
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
            self.on_gpu = True
        else:
            self.on_gpu = False

        # Also keep raw embeddings for filtered search
        emb_path = embeddings_dir / "clip_embeddings.npy"
        if emb_path.exists():
            self.embeddings = np.load(emb_path)
        else:
            self.embeddings = None

        self.n_cards = len(self.card_ids)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[MatchResult]:
        """
        Search the full index for nearest neighbors.

        Args:
            query_embedding: 1D numpy array (embedding_dim,), L2-normalized
            top_k: number of results to return

        Returns:
            List of MatchResult sorted by score (highest first)
        """
        query = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= self.n_cards:
                continue
            results.append(MatchResult(
                card_id=self.card_ids[idx],
                score=float(score),
                rank=rank,
                embedding_index=int(idx),
            ))

        return results

    def search_filtered(
        self,
        query_embedding: np.ndarray,
        candidate_indices: list[int],
        top_k: int = 3,
    ) -> list[MatchResult]:
        """
        Search only among pre-filtered candidate indices (from hash filter).
        Uses direct numpy dot product instead of FAISS for small candidate sets.

        Args:
            query_embedding: 1D numpy array (embedding_dim,), L2-normalized
            candidate_indices: list of indices into the embedding array
            top_k: number of results to return
        """
        if self.embeddings is None:
            # Fall back to full search
            return self.search(query_embedding, top_k)

        # Direct cosine similarity (embeddings are already L2-normalized)
        candidate_embs = self.embeddings[candidate_indices]
        scores = candidate_embs @ query_embedding.astype(np.float32)

        # Get top-k
        top_local = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, local_idx in enumerate(top_local):
            global_idx = candidate_indices[local_idx]
            results.append(MatchResult(
                card_id=self.card_ids[global_idx],
                score=float(scores[local_idx]),
                rank=rank,
                embedding_index=global_idx,
            ))

        return results

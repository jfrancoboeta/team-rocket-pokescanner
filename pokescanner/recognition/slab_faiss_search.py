"""
PokéScanner — Slab Label FAISS Search

Tier-1 of 2-tier slab detection:
  cropped label → CLIP embedding → FAISS → company + label_type

Reuses the already-loaded CLIPEncoder so no second model is needed.
Only OCR remains for reading the grade number (Tier-2).
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SLAB_EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "slab_embeddings"
SLAB_MANIFEST_PATH = PROJECT_ROOT / "data" / "slab_manifest.json"


@dataclass
class SlabMatch:
    company: str        # "PSA", "CGC", "BGS", "SGC", "TAG"
    label_type: str     # "modern", "blue_vintage", "pristine_10", etc.
    score: float        # cosine similarity (0-1)
    slab_id: str        # raw FAISS hit e.g. "CGC-modern-0012"


class SlabFAISSSearch:
    """Identifies grading company + label type from a cropped slab label image."""

    def __init__(self, embeddings_dir: Optional[Path] = None):
        import faiss

        embeddings_dir = embeddings_dir or SLAB_EMBEDDINGS_DIR

        with open(embeddings_dir / "slab_id_index.json") as f:
            self.slab_ids = json.load(f)

        with open(SLAB_MANIFEST_PATH) as f:
            self.manifest = json.load(f)

        cpu_index = faiss.read_index(str(embeddings_dir / "faiss_index.bin"))

        if faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            res.setTempMemory(32 * 1024 * 1024)
            self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
        else:
            self.index = cpu_index

        self.n_slabs = len(self.slab_ids)

        # Build prefix → manifest entry map for fast lookup
        # slab_id format: "PSA-modern-0003" → manifest key "PSA-modern"
        self._id_to_meta: dict[str, dict] = {}
        for slab_id in self.slab_ids:
            key = self._manifest_key(slab_id)
            if key in self.manifest:
                self._id_to_meta[slab_id] = self.manifest[key]

    @staticmethod
    def _manifest_key(slab_id: str) -> str:
        """Strip trailing -NNNN index to get manifest key."""
        return slab_id.rsplit("-", 1)[0]

    def search(self, embedding: np.ndarray, top_k: int = 3) -> list[SlabMatch]:
        """
        Search the slab index with a pre-computed CLIP embedding.

        Args:
            embedding: 1D numpy array (embedding_dim,), L2-normalized
            top_k: number of candidates to return

        Returns:
            List of SlabMatch sorted by score descending.
        """
        query = embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= self.n_slabs:
                continue
            slab_id = self.slab_ids[idx]
            meta = self._id_to_meta.get(slab_id)
            if meta is None:
                continue
            results.append(SlabMatch(
                company=meta["company"],
                label_type=meta["label_type"],
                score=float(score),
                slab_id=slab_id,
            ))

        return results

    def identify(
        self,
        crop: np.ndarray,
        encoder,
        min_score: float = 0.50,
    ) -> Optional[SlabMatch]:
        """
        Identify company + label type from a raw label crop (numpy BGR image).

        Args:
            crop: numpy array (H, W, 3) BGR — the cropped slab label
            encoder: CLIPEncoder instance (already loaded in main)
            min_score: minimum cosine similarity to accept a match

        Returns:
            Best SlabMatch if score >= min_score, else None.
        """
        embedding = encoder.encode(crop)
        results = self.search(embedding, top_k=1)
        if not results:
            return None
        best = results[0]
        return best if best.score >= min_score else None

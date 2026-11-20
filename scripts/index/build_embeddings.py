"""
PokéScanner — CLIP Embeddings + FAISS Index

Computes CLIP embeddings for all card images and builds a
FAISS index for sub-0.1ms nearest-neighbor search.

Reads model config from configs/settings.json (clip_model, clip_pretrained).
Can be overridden with --model and --pretrained flags.

Requirements:
  pip install open-clip-torch faiss-gpu torch

Usage:
  python scripts/index/build_embeddings.py                    # Uses settings.json
  python scripts/index/build_embeddings.py --model ViT-L-14   # Override model
  python scripts/index/build_embeddings.py --batch-size 64    # Adjust for your VRAM
  python scripts/index/build_embeddings.py --test              # Run retrieval test after
"""

import json
import argparse
import time
import numpy as np
from pathlib import Path

import torch
import open_clip
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "card_manifest.json"
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "embeddings"


def build_embeddings(
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
    batch_size: int = 128,
):
    """Compute CLIP embeddings for all card images."""
    print(f"  Loading CLIP model: {model_name} ({pretrained})...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device).eval()

    if device == "cuda":
        # Use FP16 for faster inference on GPU
        model = model.half()
        print(f"  Using GPU: {torch.cuda.get_device_name(0)} (FP16)")
    else:
        print(f"  ⚠ No GPU detected — this will be slow!")

    # Load manifest
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    card_ids = []
    image_paths = []
    for card_id, info in manifest.items():
        img_path = PROJECT_ROOT / (info.get("image_local_path", "") or info.get("image_path", ""))
        if img_path.exists():
            card_ids.append(card_id)
            image_paths.append(img_path)

    print(f"  Processing {len(card_ids)} card images in batches of {batch_size}...")

    all_embeddings = []
    start_time = time.time()

    for i in tqdm(range(0, len(image_paths), batch_size), desc="  Encoding", unit="batch"):
        batch_paths = image_paths[i:i + batch_size]
        batch_images = []

        for img_path in batch_paths:
            try:
                img = Image.open(img_path).convert("RGB")
                img_tensor = preprocess(img)
                batch_images.append(img_tensor)
            except Exception:
                # Use a zero tensor as placeholder for failed images
                batch_images.append(torch.zeros_like(preprocess(Image.new("RGB", (224, 224)))))

        batch_tensor = torch.stack(batch_images).to(device)
        if device == "cuda":
            batch_tensor = batch_tensor.half()

        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            embeddings = model.encode_image(batch_tensor)
            # L2 normalize for cosine similarity via inner product
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu().float().numpy())

    elapsed = time.time() - start_time
    embeddings_array = np.vstack(all_embeddings)
    embedding_dim = embeddings_array.shape[1]

    print(f"\n  ✓ Computed {len(card_ids)} embeddings in {elapsed:.1f}s")
    print(f"    ({len(card_ids) / elapsed:.0f} images/sec)")
    print(f"    Embedding dimension: {embedding_dim}")

    # Save embeddings and index
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_DIR / "clip_embeddings.npy", embeddings_array)
    with open(EMBEDDINGS_DIR / "card_id_index.json", "w") as f:
        json.dump(card_ids, f)

    # Save model info for later loading
    with open(EMBEDDINGS_DIR / "model_info.json", "w") as f:
        json.dump({
            "model_name": model_name,
            "pretrained": pretrained,
            "embedding_dim": embedding_dim,
            "num_cards": len(card_ids),
            "build_time": elapsed,
            "build_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2)

    size_mb = embeddings_array.nbytes / 1024 / 1024
    print(f"    Array size: {size_mb:.1f} MB")
    print(f"  📁 Saved to: {EMBEDDINGS_DIR}")

    return embeddings_array, card_ids


def build_faiss_index(embeddings: np.ndarray):
    """Build a FAISS index for fast similarity search."""
    print("\n  Building FAISS index...")

    try:
        import faiss

        embedding_dim = embeddings.shape[1]
        n_vectors = embeddings.shape[0]

        # Use inner product (cosine similarity since embeddings are L2-normalized)
        index = faiss.IndexFlatIP(embedding_dim)
        index.add(embeddings.astype(np.float32))

        # Save CPU index
        faiss_path = EMBEDDINGS_DIR / "faiss_index.bin"
        faiss.write_index(index, str(faiss_path))

        # Quick benchmark
        query = embeddings[0:1]  # Use first card as test query
        start = time.time()
        for _ in range(1000):
            scores, indices = index.search(query, 5)
        elapsed = (time.time() - start) / 1000 * 1000  # ms per query

        print(f"  ✓ FAISS index built: {n_vectors} vectors × {embedding_dim} dims")
        print(f"    Search latency: {elapsed:.3f} ms per query (top-5)")
        print(f"    Index size: {faiss_path.stat().st_size / 1024 / 1024:.1f} MB")
        print(f"  📁 Saved to: {faiss_path}")

        return index

    except ImportError:
        print("  ⚠ faiss-gpu not installed. Install with: pip install faiss-gpu")
        print("    The embeddings are saved — you can build the index later.")
        return None


def test_retrieval(embeddings: np.ndarray, card_ids: list, index, n_tests: int = 20):
    """Quick sanity check: query each card and see if it finds itself."""
    print(f"\n  Running retrieval test ({n_tests} queries)...")

    import random
    test_indices = random.sample(range(len(card_ids)), min(n_tests, len(card_ids)))

    top1_correct = 0
    top3_correct = 0
    top5_correct = 0

    for idx in test_indices:
        query = embeddings[idx:idx + 1]
        scores, result_indices = index.search(query, 5)

        if result_indices[0][0] == idx:
            top1_correct += 1
        if idx in result_indices[0][:3]:
            top3_correct += 1
        if idx in result_indices[0][:5]:
            top5_correct += 1

    print(f"  Self-retrieval accuracy (sanity check):")
    print(f"    Top-1: {top1_correct}/{n_tests} ({top1_correct / n_tests * 100:.0f}%)")
    print(f"    Top-3: {top3_correct}/{n_tests} ({top3_correct / n_tests * 100:.0f}%)")
    print(f"    Top-5: {top5_correct}/{n_tests} ({top5_correct / n_tests * 100:.0f}%)")

    if top1_correct == n_tests:
        print("  ✓ Perfect self-retrieval — index is working correctly")
    else:
        print("  ⚠ Imperfect self-retrieval — check for duplicate/corrupt images")


def main():
    # Read defaults from settings.json
    settings_path = PROJECT_ROOT / "configs" / "settings.json"
    default_model = "ViT-H-14"
    default_pretrained = "laion2b_s32b_b79k"
    if settings_path.exists():
        import json as _json
        with open(settings_path) as f:
            cfg = _json.load(f)
            # Try nested under "recognition" first, then top-level
            rec = cfg.get("recognition", cfg)
            default_model = rec.get("clip_model", default_model)
            default_pretrained = rec.get("clip_pretrained", default_pretrained)

    parser = argparse.ArgumentParser(description="PokéScanner — CLIP Embedding Builder")
    parser.add_argument("--model", type=str, default=default_model,
                        help=f"CLIP model name (default: {default_model})")
    parser.add_argument("--pretrained", type=str, default=default_pretrained,
                        help=f"Pretrained weights source (default: {default_pretrained})")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Batch size for GPU inference (default: 128)")
    parser.add_argument("--test", action="store_true",
                        help="Run retrieval accuracy test after building")
    parser.add_argument("--skip-embeddings", action="store_true",
                        help="Skip embedding computation, just rebuild FAISS index")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════╗")
    print("║  PokéScanner — CLIP Embedding + FAISS Builder║")
    print("╚══════════════════════════════════════════════╝")
    print()

    if not MANIFEST_PATH.exists():
        print("  ✗ No manifest found. Run download_cards.py first.")
        return

    if args.skip_embeddings:
        emb_path = EMBEDDINGS_DIR / "clip_embeddings.npy"
        idx_path = EMBEDDINGS_DIR / "card_id_index.json"
        if not emb_path.exists():
            print("  ✗ No embeddings found to index.")
            return
        embeddings = np.load(emb_path)
        with open(idx_path, "r") as f:
            card_ids = json.load(f)
    else:
        embeddings, card_ids = build_embeddings(
            model_name=args.model,
            pretrained=args.pretrained,
            batch_size=args.batch_size,
        )

    index = build_faiss_index(embeddings)

    if args.test and index is not None:
        test_retrieval(embeddings, card_ids, index)

    print()
    print("  ✓ Phase 2 complete! Data foundation is ready.")
    print()
    print("  Next steps:")
    print("    1. Run the main app:  python main.py")
    print("    2. Or test manually:  python -c \"from pokescanner.recognition.faiss_search import ...\"")


if __name__ == "__main__":
    main()
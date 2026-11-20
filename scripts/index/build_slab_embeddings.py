"""
PokéScanner — Slab Label CLIP Embeddings + FAISS Index

Tier-1 of the 2-tier slab detection system:
  cropped label → FAISS → company + label_type → then OCR for grade only

Each entry in slab_manifest.json points to a FOLDER of images (images_dir).
All images in that folder are embedded and added to the FAISS index under IDs
like "PSA-modern-0000", "PSA-modern-0001", etc. — the prefix maps back to the
manifest key, so a FAISS hit tells you company + label_type immediately.

Folder structure:
  data/slab_labels/
    unsorted/             ← auto-cropped by crop_slab_labels.py, sort manually
    PSA/modern/           ← drop sorted label images here
    PSA/vintage/
    CGC/modern/
    CGC/blue_vintage/
    CGC/pristine_10/
    BGS/standard/
    BGS/black_label_10/
    BGS/vintage/
    SGC/modern/
    SGC/vintage/
    TAG/standard/
    ACE/standard/

Usage:
  python scripts/index/build_slab_embeddings.py           # full build
  python scripts/index/build_slab_embeddings.py --test    # run self-retrieval test after
  python scripts/index/build_slab_embeddings.py --skip-embeddings  # rebuild FAISS only
  python scripts/index/build_slab_embeddings.py --summary  # show image counts per type
"""

import json
import argparse
import time
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
import open_clip
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "slab_manifest.json"
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "slab_embeddings"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        print(f"  ✗ Manifest not found: {MANIFEST_PATH}")
        raise FileNotFoundError(MANIFEST_PATH)
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def print_summary(manifest: dict) -> None:
    """Show how many label images are ready per company/type."""
    print("\n  Label images per type:")
    total = 0
    empty = []
    for key, info in manifest.items():
        folder = PROJECT_ROOT / info["images_dir"]
        n = len([f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS]) if folder.exists() else 0
        status = f"{n:3d} image(s)" if n > 0 else "  0  (empty)"
        icon = "✓" if n > 0 else "·"
        print(f"    {icon}  {key:28s}  {status}")
        total += n
        if n == 0:
            empty.append(key)
    print(f"\n  Total: {total} images across {len(manifest)} label types")
    if empty:
        print(f"  Empty types ({len(empty)}): {', '.join(empty)}")


def collect_images(manifest: dict) -> tuple[list[str], list[Path]]:
    """
    Walk each manifest entry's images_dir and collect all images.
    Returns parallel lists: slab_ids (e.g. 'PSA-modern-0003') and image paths.
    """
    slab_ids = []
    image_paths = []

    for key, info in manifest.items():
        folder = PROJECT_ROOT / info["images_dir"]
        if not folder.exists():
            continue
        imgs = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS)
        for i, img_path in enumerate(imgs):
            slab_ids.append(f"{key}-{i:04d}")
            image_paths.append(img_path)

    return slab_ids, image_paths


def build_embeddings(
    model_name: str = "ViT-H-14",
    pretrained: str = "laion2b_s32b_b79k",
    batch_size: int = 64,
) -> tuple[np.ndarray, list[str]]:
    """Compute CLIP embeddings for all slab label images."""
    print(f"  Loading CLIP model: {model_name} ({pretrained})...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device).eval()

    if device == "cuda":
        model = model.half()
        print(f"  Using GPU: {torch.cuda.get_device_name(0)} (FP16)")
    else:
        print(f"  Warning: No GPU — this will be slow!")

    manifest = load_manifest()
    slab_ids, image_paths = collect_images(manifest)

    if not slab_ids:
        print("  No images found. Add crops to data/slab_labels/<COMPANY>/<label_type>/")
        return np.array([]), []

    # Show per-type breakdown
    counts = defaultdict(int)
    for sid in slab_ids:
        key = "-".join(sid.split("-")[:-1])  # strip trailing -NNNN
        counts[key] += 1
    print(f"\n  Images to embed:")
    for key, n in counts.items():
        print(f"    {key:28s}  {n} image(s)")
    print(f"\n  Total: {len(slab_ids)} images")

    all_embeddings = []
    start_time = time.time()

    for i in tqdm(range(0, len(image_paths), batch_size), desc="  Encoding", unit="batch"):
        batch_paths = image_paths[i:i + batch_size]
        batch_images = []
        for img_path in batch_paths:
            try:
                img = Image.open(img_path).convert("RGB")
                batch_images.append(preprocess(img))
            except Exception:
                batch_images.append(torch.zeros_like(preprocess(Image.new("RGB", (224, 224)))))

        batch_tensor = torch.stack(batch_images).to(device)
        if device == "cuda":
            batch_tensor = batch_tensor.half()

        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            embeddings = model.encode_image(batch_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu().float().numpy())

    elapsed = time.time() - start_time
    embeddings_array = np.vstack(all_embeddings)
    embedding_dim = embeddings_array.shape[1]

    print(f"\n  ✓ Computed {len(slab_ids)} embeddings in {elapsed:.1f}s")
    print(f"    Embedding dimension: {embedding_dim}")

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_DIR / "clip_embeddings.npy", embeddings_array)
    with open(EMBEDDINGS_DIR / "slab_id_index.json", "w") as f:
        json.dump(slab_ids, f, indent=2)

    with open(EMBEDDINGS_DIR / "model_info.json", "w") as f:
        json.dump({
            "model_name": model_name,
            "pretrained": pretrained,
            "embedding_dim": embedding_dim,
            "num_embeddings": len(slab_ids),
            "build_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2)

    print(f"    Array size: {embeddings_array.nbytes / 1024 / 1024:.2f} MB")
    print(f"  Saved to: {EMBEDDINGS_DIR}")
    return embeddings_array, slab_ids


def build_faiss_index(embeddings: np.ndarray) -> object:
    print("\n  Building FAISS index...")
    try:
        import faiss
        embedding_dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(embedding_dim)
        index.add(embeddings.astype(np.float32))

        faiss_path = EMBEDDINGS_DIR / "faiss_index.bin"
        faiss.write_index(index, str(faiss_path))

        query = embeddings[0:1]
        start = time.time()
        for _ in range(1000):
            index.search(query, 3)
        latency_ms = (time.time() - start)

        print(f"  ✓ FAISS index: {embeddings.shape[0]} vectors × {embedding_dim} dims")
        print(f"    Search latency: {latency_ms:.3f} ms per query (top-3)")
        print(f"    Index size: {faiss_path.stat().st_size / 1024:.1f} KB")
        return index

    except ImportError:
        print("  faiss not installed: pip install faiss-gpu")
        return None


def slab_id_to_label(slab_id: str, manifest: dict) -> dict | None:
    """Convert a FAISS result ID like 'PSA-modern-0003' back to manifest entry."""
    key = "-".join(slab_id.split("-")[:-1])
    return manifest.get(key)


def test_retrieval(embeddings: np.ndarray, slab_ids: list, index) -> None:
    print(f"\n  Running self-retrieval test ({len(slab_ids)} queries)...")
    manifest = load_manifest()

    correct_exact = 0
    correct_type = 0   # same label_type even if different image
    for idx in range(len(slab_ids)):
        query = embeddings[idx:idx + 1]
        _, result_indices = index.search(query, 1)
        hit_id = slab_ids[result_indices[0][0]]

        if result_indices[0][0] == idx:
            correct_exact += 1

        # Check label_type match (hits from same folder are a win)
        query_key = "-".join(slab_ids[idx].split("-")[:-1])
        hit_key   = "-".join(hit_id.split("-")[:-1])
        if query_key == hit_key:
            correct_type += 1

    n = len(slab_ids)
    print(f"  Exact image match : {correct_exact}/{n} ({correct_exact/n*100:.0f}%)")
    print(f"  Label type match  : {correct_type}/{n} ({correct_type/n*100:.0f}%)")
    if correct_type == n:
        print("  ✓ Perfect label-type retrieval")
    else:
        print("  Check images that confused the index and add more samples for those types")


def main():
    settings_path = PROJECT_ROOT / "configs" / "settings.json"
    default_model = "ViT-H-14"
    default_pretrained = "laion2b_s32b_b79k"
    if settings_path.exists():
        with open(settings_path) as f:
            cfg = json.load(f)
        rec = cfg.get("recognition", cfg)
        default_model = rec.get("clip_model", default_model)
        default_pretrained = rec.get("clip_pretrained", default_pretrained)

    parser = argparse.ArgumentParser(description="PokéScanner — Slab Label Embedding Builder")
    parser.add_argument("--model", type=str, default=default_model)
    parser.add_argument("--pretrained", type=str, default=default_pretrained)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test", action="store_true", help="Run self-retrieval test after building")
    parser.add_argument("--skip-embeddings", action="store_true", help="Rebuild FAISS from existing embeddings")
    parser.add_argument("--summary", action="store_true", help="Show image counts per label type and exit")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════╗")
    print("║  PokéScanner — Slab Label Embedding Builder  ║")
    print("╚══════════════════════════════════════════════╝")

    manifest = load_manifest()

    if args.summary:
        print_summary(manifest)
        return

    print_summary(manifest)
    print()

    if args.skip_embeddings:
        emb_path = EMBEDDINGS_DIR / "clip_embeddings.npy"
        idx_path = EMBEDDINGS_DIR / "slab_id_index.json"
        if not emb_path.exists():
            print("  No embeddings found. Run without --skip-embeddings first.")
            return
        embeddings = np.load(emb_path)
        with open(idx_path) as f:
            slab_ids = json.load(f)
    else:
        embeddings, slab_ids = build_embeddings(
            model_name=args.model,
            pretrained=args.pretrained,
            batch_size=args.batch_size,
        )
        if len(slab_ids) == 0:
            return

    index = build_faiss_index(embeddings)

    if args.test and index is not None:
        test_retrieval(embeddings, slab_ids, index)

    print()
    print("  ✓ Slab embeddings ready.")
    print()
    print("  Workflow:")
    print("    1. py scripts/training/crop_slab_labels.py       # auto-crop from training frames")
    print("    2. Sort unsorted/ → slab_labels/<CO>/<type>/")
    print("    3. py scripts/index/build_slab_embeddings.py  # rebuild index")


if __name__ == "__main__":
    main()

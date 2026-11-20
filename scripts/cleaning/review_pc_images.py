"""
PokéScanner — PC Extras Manual Reviewer

Phase 1: YOLO triage — auto-approves clean full-frame scans, queues the rest.
         Suspicious product names are NEVER auto-approved regardless of YOLO result.

Phase 2: Tkinter keyboard reviewer for queued images.

Controls (review mode):
  Y / Space   Keep image as-is
  N           Delete + remove from manifest
  C           Preview YOLO crop  →  Y=accept  N=reject  R=manual instead
  R           Manual crop  (click-drag rectangle)
  S / →       Skip (decide later)
  B / ←       Go back one
  Q           Quit and save progress

Controls (crop preview):
  Y / Space   Accept crop
  N           Reject (back to original)
  R           Switch to manual crop instead

Controls (manual crop):
  Click+drag  Draw crop rectangle (green outline)
  Enter       Apply crop → preview
  Esc         Cancel

Usage:
  py scripts/cleaning/review_pc_images.py
  py scripts/cleaning/review_pc_images.py --skip-triage    # queue all pc- images
  py scripts/cleaning/review_pc_images.py --resume         # continue saved session
  py scripts/cleaning/review_pc_images.py --dry-run        # triage only, no UI
"""

import sys
import json
import re
import argparse
from pathlib import Path

import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageDraw
import cv2
import numpy as np
from tqdm import tqdm

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT    = Path(__file__).resolve().parents[2]
MANIFEST_PATH   = PROJECT_ROOT / "data" / "card_manifest.json"
IMAGES_DIR      = PROJECT_ROOT / "data" / "card_images"
PROGRESS_PATH   = PROJECT_ROOT / "data" / "review_pc_progress.json"

TARGET_W, TARGET_H   = 600, 825
FILL_RATIO_AUTO      = 0.85   # fill ratio above which YOLO scan is trusted for auto-approve
CARD_CONF            = 0.30   # low threshold — don't miss edge cases during triage
SLAB_CONF            = 0.40

NON_CARD_PHRASES = [
    "deck box", "deck case", "card case", "card sleeve", "card box",
    "booster box", "booster bundle", "booster pack",
    "elite trainer box", "elite trainer kit",
    "carrying case", "collector box", "collector chest", "collectors chest",
    "collector's chest", "album box", "hanger box", "poster pack box",
    "gift box", "mystery box", "starter gift box", "pencil case", "cd-rom",
    "build & battle", "build and battle",
    "battle deck", "battle box", "vmax battle box",
    "v battle deck", "premier deck holder",
    "prerelease kit", "pre-release kit",
    "sampling pack", "fun pack", "match battle pack",
    "3 card pack", "trade and play kit",
    "special collection", "premium collection",
    "pin collection", "figure collection",
    "v collection", "gx collection", "vmax collection", "ex collection",
    "tech sticker collection", "back to school",
    "case file", "case file display",
    "special card set", "special set", "starter set",
    "playmat", "binder", "portfolio", "sleeves", "plush",
]


def is_product(name: str) -> bool:
    if re.search(r'#[0-9a-zA-Z]', name):
        return False
    low = name.lower()
    if any(p in low for p in NON_CARD_PHRASES):
        return True
    if re.search(r'\bbox\b', low) and "box topper" not in low:
        return True
    return False


def _order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    sorted_by_y = pts[np.argsort(pts[:, 1])]
    top, bottom = sorted_by_y[:2], sorted_by_y[2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_card(model, img_bgr: np.ndarray):
    """Returns (corners_or_None, fill_ratio)."""
    results = model(img_bgr, conf=CARD_CONF, iou=0.4, verbose=False)
    best, best_conf = None, 0.0
    ih, iw = img_bgr.shape[:2]
    for result in results:
        if hasattr(result, 'obb') and result.obb is not None and len(result.obb):
            for obb in result.obb:
                conf = float(obb.conf[0].cpu())
                if conf > best_conf:
                    best_conf = conf
                    best = _order_corners(obb.xyxyxyxy[0].cpu().numpy())
        elif hasattr(result, 'boxes') and result.boxes is not None:
            for box in result.boxes:
                conf = float(box.conf[0].cpu())
                if conf > best_conf:
                    best_conf = conf
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    best = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], dtype=np.float32)
    if best is None:
        return None, 0.0
    area = float(cv2.contourArea(best.astype(np.int32)))
    return best, area / (iw * ih)


def detect_slab(model, img_bgr: np.ndarray) -> bool:
    if model is None:
        return False
    results = model(img_bgr, conf=SLAB_CONF, iou=0.4, verbose=False)
    for result in results:
        if hasattr(result, 'obb') and result.obb is not None and len(result.obb):
            return True
        if hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes):
            return True
    return False


def yolo_crop_bgr(img_bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    corners = corners.copy()
    cx, cy = corners[:, 0].mean(), corners[:, 1].mean()
    corners[:, 0] = cx + (corners[:, 0] - cx) * 0.95
    corners[:, 1] = cy + (corners[:, 1] - cy) * 0.95
    w1 = float(np.linalg.norm(corners[1] - corners[0]))
    w2 = float(np.linalg.norm(corners[2] - corners[3]))
    h1 = float(np.linalg.norm(corners[3] - corners[0]))
    h2 = float(np.linalg.norm(corners[2] - corners[1]))
    ow = max(int(max(w1, w2)), 200)
    oh = max(int(max(h1, h2)), 280)
    if ow > oh:
        ow, oh = oh, ow
    dst = np.array([[0,0],[ow-1,0],[ow-1,oh-1],[0,oh-1]], dtype=np.float32)
    try:
        M = cv2.getPerspectiveTransform(corners, dst)
        warped = cv2.warpPerspective(img_bgr, M, (ow, oh), flags=cv2.INTER_LANCZOS4)
        return cv2.resize(warped, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)
    except cv2.error:
        return cv2.resize(img_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)


def rect_crop_bgr(img_bgr: np.ndarray, x1, y1, x2, y2) -> np.ndarray:
    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])
    x1, y1 = max(x1, 0), max(y1, 0)
    cropped = img_bgr[y1:y2, x1:x2]
    if cropped.size == 0:
        return img_bgr
    return cv2.resize(cropped, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)


def load_models():
    sys.path.insert(0, str(PROJECT_ROOT))
    from ultralytics import YOLO
    cp = PROJECT_ROOT / "models" / "card_detector.pt"
    ce = cp.with_suffix(".engine")
    card_model = YOLO(str(ce if ce.exists() else cp), task="obb")
    sp = PROJECT_ROOT / "models" / "slab_detector.pt"
    se = sp.with_suffix(".engine")
    slab_model = None
    if sp.exists() or se.exists():
        slab_model = YOLO(str(se if se.exists() else sp), task="obb")
    return card_model, slab_model


def run_triage(all_images, manifest, card_model, slab_model, skip_done: set):
    img_to_id = {}
    for cid, info in manifest.items():
        ip = info.get("image_path", "")
        if ip:
            img_to_id[str(PROJECT_ROOT / ip)] = cid

    auto_approved, queue = [], []
    with tqdm(total=len(all_images), desc="  Triage", unit="img") as pbar:
        for img_path in all_images:
            ps = str(img_path)
            if ps in skip_done:
                pbar.update(1)
                continue
            cid   = img_to_id.get(ps, "")
            info  = manifest.get(cid, {})
            name  = info.get("name", "")

            # Product name → always queue regardless of YOLO
            if is_product(name):
                queue.append((img_path, "product name"))
                pbar.update(1)
                continue

            img_bgr = cv2.imread(ps)
            if img_bgr is None:
                queue.append((img_path, "unreadable"))
                pbar.update(1)
                continue

            corners, fill = detect_card(card_model, img_bgr)
            has_slab = detect_slab(slab_model, img_bgr)

            if has_slab:
                queue.append((img_path, f"slab detected (fill={fill:.0%})"))
            elif corners is None:
                queue.append((img_path, "no card detected"))
            elif fill < FILL_RATIO_AUTO:
                queue.append((img_path, f"low fill {fill:.0%}"))
            else:
                auto_approved.append(img_path)

            pbar.update(1)

    return auto_approved, queue


# ─────────────────────────────── Tkinter UI ──────────────────────────────────

DARK_BG   = "#16213e"
DARK_PANEL= "#0f3460"
TEXT_FG   = "#e0e0e0"
ACCENT    = "#00d4ff"
WARN      = "#ff9944"
GREEN     = "#00ff88"
RED       = "#ff4466"

DISPLAY_MAX = 720


class Reviewer:
    def __init__(self, queue, manifest, card_model, saved_decisions: dict):
        self.queue        = queue
        self.manifest     = manifest
        self.card_model   = card_model
        self.decisions    = dict(saved_decisions)   # str(path) → 'keep'|'delete'|'skip'
        self.idx          = 0
        self.state        = "review"   # review | crop_preview | manual_crop

        # Current image state
        self._bgr         = None
        self._corners     = None       # YOLO corners for current image
        self._crop_bgr    = None       # pending crop result (ndarray)
        self._scale       = (1.0, 1.0) # (sx, sy): canvas px → image px
        self._rect_start  = None
        self._rect_id     = None
        self._manual_coords = None

        # Build reverse lookup once
        self._img_to_id = {}
        for cid, info in manifest.items():
            ip = info.get("image_path", "")
            if ip:
                self._img_to_id[str(PROJECT_ROOT / ip)] = cid

        # Find first undecided
        while self.idx < len(self.queue) and str(self.queue[self.idx][0]) in self.decisions:
            self.idx += 1

        self._build_ui()
        self._show_current()

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title("PokéScanner — PC Image Reviewer")
        self.root.configure(bg=DARK_BG)
        self.root.bind("<Key>", self._on_key)

        # Info bar
        top = tk.Frame(self.root, bg=DARK_PANEL, pady=4)
        top.pack(fill="x")
        self.info_var   = tk.StringVar()
        self.reason_var = tk.StringVar()
        tk.Label(top, textvariable=self.info_var,   bg=DARK_PANEL, fg=TEXT_FG,
                 font=("Consolas", 11, "bold")).pack(anchor="w", padx=8)
        tk.Label(top, textvariable=self.reason_var, bg=DARK_PANEL, fg=WARN,
                 font=("Consolas", 9)).pack(anchor="w", padx=8)

        # Canvas
        self.canvas = tk.Canvas(self.root, bg="#0a0a1a", highlightthickness=0,
                                width=DISPLAY_MAX, height=DISPLAY_MAX)
        self.canvas.pack(padx=8, pady=6)
        self.canvas.bind("<ButtonPress-1>",   self._drag_start)
        self.canvas.bind("<B1-Motion>",       self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)

        # Status bar
        self.status_var = tk.StringVar()
        tk.Label(self.root, textvariable=self.status_var,
                 bg="#060616", fg=ACCENT, font=("Consolas", 9), pady=4,
                 anchor="w").pack(fill="x", padx=8)

    def _status_review(self):
        self.status_var.set(
            "  Y/Space=Keep   N=Delete   C=YOLO crop preview   R=Manual crop   S/→=Skip   B/←=Back   Q=Quit"
        )

    def _status_crop_preview(self):
        self.status_var.set("  CROP PREVIEW  —  Y/Space=Accept   N=Reject   R=Manual instead")

    def _status_manual(self):
        self.status_var.set("  MANUAL CROP  —  Click+drag to select   Enter=Apply   Esc=Cancel")

    def _show_image(self, img_bgr: np.ndarray, corners=None):
        ih, iw = img_bgr.shape[:2]
        scale = min(DISPLAY_MAX / iw, DISPLAY_MAX / ih)
        dw, dh = int(iw * scale), int(ih * scale)
        self._scale = (iw / dw, ih / dh)

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((dw, dh), Image.LANCZOS)

        if corners is not None:
            draw = ImageDraw.Draw(pil)
            pts = [(int(c[0] * scale), int(c[1] * scale)) for c in corners]
            draw.polygon([coord for pt in pts for coord in pt], outline=GREEN, width=2)

        self.canvas.config(width=dw, height=dh)
        self._tk_img = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk_img)
        self.root.geometry("")  # auto-resize window

    def _show_current(self):
        # Skip already-decided
        while self.idx < len(self.queue) and str(self.queue[self.idx][0]) in self.decisions:
            self.idx += 1

        if self.idx >= len(self.queue):
            self._finish()
            return

        img_path, reason = self.queue[self.idx]
        cid   = self._img_to_id.get(str(img_path), "")
        info  = self.manifest.get(cid, {})
        name  = info.get("name", "")
        sname = info.get("set_name", "")

        total   = len(self.queue)
        decided = sum(1 for v in self.decisions.values() if v != "skip")
        skipped = sum(1 for v in self.decisions.values() if v == "skip")
        self.info_var.set(f"  [{self.idx+1}/{total}]  {name[:55]}  |  {sname[:35]}")
        self.reason_var.set(
            f"  Reason: {reason}  |  Done: {decided} deleted/kept, {skipped} skipped  |  {cid}"
        )

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            self._record("delete")
            return

        self._bgr     = img_bgr
        self._corners, _ = detect_card(self.card_model, img_bgr)

        self.state = "review"
        self._show_image(img_bgr, corners=self._corners)
        self._status_review()

    def _on_key(self, event):
        k = event.keysym.lower()

        if self.state == "review":
            if k in ("y", "space"):
                self._record("keep")
            elif k == "n":
                self._record("delete")
            elif k == "c":
                self._yolo_preview()
            elif k == "r":
                self._start_manual()
            elif k in ("s", "right"):
                self._record("skip")
            elif k in ("b", "left"):
                self._go_back()
            elif k == "q":
                self._quit()

        elif self.state == "crop_preview":
            if k in ("y", "space"):
                self._record_crop()
            elif k == "n":
                self.state = "review"
                self._show_image(self._bgr, corners=self._corners)
                self._status_review()
            elif k == "r":
                self._start_manual()

        elif self.state == "manual_crop":
            if k == "return":
                self._apply_manual()
            elif k == "escape":
                self.state = "review"
                self._show_image(self._bgr, corners=self._corners)
                self._status_review()

    # ── crop paths ──────────────────────────────────────────────────────────

    def _yolo_preview(self):
        if self._corners is None:
            self.reason_var.set(self.reason_var.get() + "   ⚠ No YOLO detection — switching to manual crop")
            self._start_manual()
            return
        self._crop_bgr = yolo_crop_bgr(self._bgr, self._corners)
        self.state = "crop_preview"
        self._show_image(self._crop_bgr)
        self._status_crop_preview()

    def _start_manual(self):
        self.state = "manual_crop"
        self._rect_start = None
        self._rect_id    = None
        self._manual_coords = None
        self._show_image(self._bgr)
        self._status_manual()

    def _drag_start(self, event):
        if self.state != "manual_crop":
            return
        self._rect_start = (event.x, event.y)
        if self._rect_id:
            self.canvas.delete(self._rect_id)
            self._rect_id = None

    def _drag_move(self, event):
        if self.state != "manual_crop" or not self._rect_start:
            return
        if self._rect_id:
            self.canvas.delete(self._rect_id)
        x0, y0 = self._rect_start
        self._rect_id = self.canvas.create_rectangle(
            x0, y0, event.x, event.y, outline=GREEN, width=2, dash=(4, 2)
        )

    def _drag_end(self, event):
        if self.state != "manual_crop" or not self._rect_start:
            return
        self._manual_coords = (*self._rect_start, event.x, event.y)

    def _apply_manual(self):
        if not self._manual_coords:
            return
        sx, sy = self._scale
        cx1, cy1, cx2, cy2 = self._manual_coords
        x1, y1 = int(cx1 * sx), int(cy1 * sy)
        x2, y2 = int(cx2 * sx), int(cy2 * sy)
        self._crop_bgr = rect_crop_bgr(self._bgr, x1, y1, x2, y2)
        self.state = "crop_preview"
        self._show_image(self._crop_bgr)
        self._status_crop_preview()

    # ── decision recording ───────────────────────────────────────────────────

    def _record(self, decision: str):
        path_str = str(self.queue[self.idx][0])
        self.decisions[path_str] = decision
        _save_progress(self.decisions)
        self.idx += 1
        self._show_current()

    def _record_crop(self):
        path_str = str(self.queue[self.idx][0])
        # Write crop to disk immediately; record 'keep' (already replaced)
        cv2.imwrite(path_str, self._crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.decisions[path_str] = "cropped"
        _save_progress(self.decisions)
        self.idx += 1
        self._show_current()

    def _go_back(self):
        if self.idx == 0:
            return
        self.idx -= 1
        # Remove previous decision so it shows again
        path_str = str(self.queue[self.idx][0])
        self.decisions.pop(path_str, None)
        _save_progress(self.decisions)
        self._show_current()

    # ── finish / quit ────────────────────────────────────────────────────────

    def _finish(self):
        keeps   = sum(1 for v in self.decisions.values() if v == "keep")
        deletes = sum(1 for v in self.decisions.values() if v == "delete")
        crops   = sum(1 for v in self.decisions.values() if v == "cropped")
        skips   = sum(1 for v in self.decisions.values() if v == "skip")
        msg = (
            f"All images reviewed!\n\n"
            f"Keep   : {keeps}\n"
            f"Delete : {deletes}\n"
            f"Cropped: {crops}\n"
            f"Skipped: {skips}\n\n"
            f"Apply deletions and save manifest?"
        )
        if messagebox.askyesno("Done", msg):
            self.root.quit()

    def _quit(self):
        done = sum(1 for v in self.decisions.values() if v != "skip")
        if messagebox.askyesno("Quit", f"Save {done} decisions and quit?\n(Progress is auto-saved, you can resume.)"):
            self.root.quit()

    def run(self) -> dict:
        self.root.mainloop()
        try:
            self.root.destroy()
        except Exception:
            pass
        return self.decisions

    def apply_deletes(self):
        """Delete files + remove manifest entries for 'delete' decisions."""
        removed = 0
        for path_str, decision in self.decisions.items():
            if decision != "delete":
                continue
            path = Path(path_str)
            cid  = self._img_to_id.get(path_str, "")
            path.unlink(missing_ok=True)
            if cid and cid in self.manifest:
                del self.manifest[cid]
            removed += 1
        return removed


# ── Progress persistence ──────────────────────────────────────────────────────

def _save_progress(decisions: dict):
    with open(PROGRESS_PATH, "w") as f:
        json.dump(decisions, f)


def _load_progress() -> dict:
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    return {}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-triage", action="store_true",
                        help="Queue all pc- images, skip auto-approval step")
    parser.add_argument("--resume",      action="store_true",
                        help="Continue from saved progress (skips already-decided images)")
    parser.add_argument("--dry-run",     action="store_true",
                        help="Triage only — report queue size, no UI")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║  PokéScanner — PC Extras Manual Reviewer              ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    pc_dirs = sorted(IMAGES_DIR.glob("pc-*"))
    all_images = []
    for d in pc_dirs:
        all_images.extend(sorted(d.glob("*.jpg")))
    print(f"  PC images found: {len(all_images):,}  across {len(pc_dirs)} folders")

    saved = _load_progress() if args.resume else {}
    if saved:
        print(f"  Resuming: {len(saved)} decisions already saved")

    # ── Phase 1: Triage ────────────────────────────────────────────────────
    if args.skip_triage:
        queue = [(p, "manual review") for p in all_images
                 if str(p) not in saved]
        print(f"  Skipped triage — queuing all {len(queue):,} images")
    else:
        print()
        print("  Loading YOLO models...")
        card_model, slab_model = load_models()
        print(f"  Card detector: ✓   Slab detector: {'✓' if slab_model else '✗ (not found)'}")
        print()

        auto_approved, queue = run_triage(all_images, manifest, card_model, slab_model, set(saved.keys()))

        print()
        print(f"  Auto-approved (clean scans): {len(auto_approved):,}")
        print(f"  Queued for manual review   : {len(queue):,}")
        for reason_label in ["product name", "slab detected", "no card detected", "low fill"]:
            n = sum(1 for _, r in queue if r.startswith(reason_label))
            if n:
                print(f"    {reason_label:<28}: {n:,}")

    if args.dry_run:
        print("\n  (dry-run — no UI launched)")
        return

    if not queue:
        print("\n  Nothing to review!")
        return

    print(f"\n  Launching reviewer for {len(queue):,} images...")
    print("  (auto-saves after every decision — safe to quit and resume)")

    # ── Phase 2: Review UI ────────────────────────────────────────────────
    reviewer = Reviewer(queue, manifest, card_model, saved)
    decisions = reviewer.run()

    # ── Phase 3: Apply deletes ────────────────────────────────────────────
    removed = reviewer.apply_deletes()
    if removed:
        with open(MANIFEST_PATH, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"\n  Deleted {removed:,} images — manifest updated ({len(manifest):,} cards)")

    keeps   = sum(1 for v in decisions.values() if v == "keep")
    crops   = sum(1 for v in decisions.values() if v == "cropped")
    skips   = sum(1 for v in decisions.values() if v == "skip")
    print(f"  Kept: {keeps}  Cropped: {crops}  Deleted: {removed}  Skipped: {skips}")

    if skips:
        print(f"\n  {skips} images were skipped — re-run to finish them.")

    if PROGRESS_PATH.exists() and skips == 0:
        PROGRESS_PATH.unlink()
        print("  Progress file cleared (all done).")
    else:
        print(f"  Progress saved to {PROGRESS_PATH.name} — run with --resume to continue.")

    print("\n  Next: py scripts/index/build_embeddings.py")


if __name__ == "__main__":
    main()

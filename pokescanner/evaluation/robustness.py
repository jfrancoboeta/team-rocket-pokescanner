"""
PokéScanner — Recognition robustness under image distortions

Building blocks for scripts/eval/robustness.py: the distortions applied to
catalog images, card-type classification from TCGCSV product data, stratified
sampling by language and card type, and accuracy summaries.

Only numpy/OpenCV here; CLIP and FAISS are loaded by the script.
"""

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

GRAY_BG = (40, 40, 40)  # stream backgrounds are dark; avoids pure-black borders CLIP never saw


# ── Distortions ─────────────────────────────────────────
# Each takes a BGR uint8 image and an rng (for patch placement), returns BGR uint8.

def gaussian_blur(img, sigma, rng=None):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def jpeg(img, quality, rng=None):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def rotate(img, degrees, rng=None):
    """Rotate on an enlarged canvas so no part of the card is cut off."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), borderMode=cv2.BORDER_CONSTANT, borderValue=GRAY_BG)


def perspective(img, tilt, rng=None):
    """Keystone tilt: the top edge shrinks by `tilt` × width, as when a card leans back."""
    h, w = img.shape[:2]
    d = tilt * w / 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[d, 0], [w - d, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=GRAY_BG)


def low_resolution(img, width, rng=None):
    """Downscale to `width` px wide, then back up: a small card in a 720p stream."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(width), max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def glare(img, strength, rng=None):
    """Soft white elliptical highlight over ~a third of the card, like a sleeve reflection."""
    rng = rng or random.Random(0)
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.2, 0.8) * h
    ax, ay = 0.40 * w, 0.25 * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2
    mask = (np.exp(-r2 ** 2) * strength)[..., None]  # flat top, soft edge: a washed-out patch
    out = img.astype(np.float32) * (1 - mask) + 255.0 * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def brightness(img, factor, rng=None):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class Distortion:
    name: str
    strength: str
    fn: Callable
    param: float = 0.0

    @property
    def label(self) -> str:
        return self.name if self.name == "none" else f"{self.name} ({self.strength})"

    def apply(self, img, rng=None):
        if self.name == "none":
            return img
        return self.fn(img, self.param, rng)


DISTORTIONS = [
    Distortion("none", "-", None),
    Distortion("blur", "σ=3", gaussian_blur, 3),
    Distortion("blur", "σ=6", gaussian_blur, 6),
    Distortion("jpeg", "q=30", jpeg, 30),
    Distortion("jpeg", "q=15", jpeg, 15),
    Distortion("jpeg", "q=5", jpeg, 5),
    Distortion("rotation", "10°", rotate, 10),
    Distortion("rotation", "-25°", rotate, -25),
    Distortion("perspective", "15%", perspective, 0.15),
    Distortion("perspective", "30%", perspective, 0.30),
    Distortion("low_res", "100 px", low_resolution, 100),
    Distortion("low_res", "50 px", low_resolution, 50),
    Distortion("glare", "50%", glare, 0.5),
    Distortion("glare", "85%", glare, 0.85),
    Distortion("brightness", "×0.5", brightness, 0.5),
    Distortion("brightness", "×1.6", brightness, 1.6),
]


# ── Subsets ─────────────────────────────────────────────

TRAINER_WORDS = ("trainer", "supporter", "item", "tool", "stadium")


def classify_card_type(card_type, has_hp: bool):
    """Map TCGCSV's "Card Type" (EN) / "CardType" (JP) value to pokemon / trainer / energy.

    Pokémon cards carry their energy type ("Fire", "Water"…); trainers say
    Supporter/Item/Tool/Stadium (JP prefixes "Trainer - "). Item cards with HP
    (fossils) are still trainers. Returns None when TCGCSV has no type.
    """
    t = (card_type or "").strip().lower()
    if not t:
        return "pokemon" if has_hp else None
    if "energy" in t:
        return "energy"
    if any(w in t for w in TRAINER_WORDS):
        return "trainer"
    return "pokemon"


def product_card_type(product: dict):
    ext = {e.get("name"): e.get("value") for e in product.get("extendedData", [])}
    value = ext.get("Card Type") or ext.get("CardType")
    return classify_card_type(value, "HP" in ext)


def language_of(card_id: str):
    if card_id.startswith("en-tcg-"):
        return "en"
    if card_id.startswith("jp-tcg-"):
        return "jp"
    return None


def stratified_sample(candidates, type_of, per_stratum: int, seed: int = 0,
                      languages=("en", "jp"), types=("pokemon", "trainer")):
    """Pick `per_stratum` card ids for each language × type cell.

    `candidates` is shuffled with `seed`; `type_of(card_id)` is called lazily
    (it may hit the network) until every cell is full or candidates run out.
    """
    pool = sorted(candidates)
    random.Random(seed).shuffle(pool)
    cells = {(lang, t): [] for lang in languages for t in types}
    for card_id in pool:
        lang = language_of(card_id)
        if lang not in languages or all(len(cells[(lang, t)]) >= per_stratum for t in types):
            continue
        t = type_of(card_id)
        if (lang, t) in cells and len(cells[(lang, t)]) < per_stratum:
            cells[(lang, t)].append(card_id)
        if all(len(v) >= per_stratum for v in cells.values()):
            break
    return cells


# ── Scoring ─────────────────────────────────────────────

def rank_of(true_id: str, retrieved_ids) -> int:
    """1-based rank of the true card in the retrieved list, 0 if absent."""
    for i, cid in enumerate(retrieved_ids):
        if cid == true_id:
            return i + 1
    return 0


def summarize(rows, group_keys=("language", "card_type")):
    """Accuracy per distortion label, overall and per subset value.

    rows: dicts with keys distortion, rank, name_match and the group_keys.
    Returns {label: {"all": stats, "en": stats, …}} where stats has n, top1, top5, name1.
    """
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    order = []
    for r in rows:
        label = r["distortion"]
        if label not in acc:
            order.append(label)
        groups = ["all"] + [r[k] for k in group_keys]
        for g in groups:
            s = acc[label][g]
            s[0] += 1
            s[1] += r["rank"] == 1
            s[2] += 1 <= r["rank"] <= 5
            s[3] += bool(r["name_match"])
    out = {}
    for label in order:
        out[label] = {
            g: {"n": n, "top1": t1 / n, "top5": t5 / n, "name1": nm / n}
            for g, (n, t1, t5, nm) in acc[label].items()
        }
    return out


def markdown_table(summary, metric: str, columns, headers) -> str:
    lines = ["| Distortion | " + " | ".join(headers) + " |",
             "|---|" + "---:|" * len(headers)]
    for label, groups in summary.items():
        cells = []
        for c in columns:
            s = groups.get(c)
            cells.append(f"{s[metric] * 100:.1f}%" if s else "-")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)

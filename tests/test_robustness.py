"""Unit tests for pokescanner.evaluation.robustness (no CLIP / data bundle needed)."""
import random

import numpy as np
import pytest

pytest.importorskip("cv2")
from pokescanner.evaluation import robustness as rb  # noqa: E402


@pytest.fixture
def card():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(165, 120, 3), dtype=np.uint8)
    img[:, :10] = 200  # some structure so blur/jpeg actually change pixels
    return img


@pytest.mark.parametrize("d", rb.DISTORTIONS, ids=lambda d: d.label)
def test_distortions_return_valid_images(card, d):
    out = d.apply(card, random.Random(0))
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3
    if d.name == "none":
        assert out is card
    else:
        assert not np.array_equal(out, card)


def test_size_preserving_distortions(card):
    for d in rb.DISTORTIONS:
        if d.name not in ("rotation",):
            assert d.apply(card, random.Random(0)).shape == card.shape, d.label


def test_rotation_enlarges_canvas(card):
    out = rb.rotate(card, 25)
    assert out.shape[0] > card.shape[0] and out.shape[1] > card.shape[1]
    assert rb.rotate(card, 0).shape == card.shape


def test_glare_brightens_and_is_seeded(card):
    a = rb.glare(card, 0.85, random.Random(1))
    b = rb.glare(card, 0.85, random.Random(1))
    assert np.array_equal(a, b)
    assert a.astype(int).sum() > card.astype(int).sum()


def test_stronger_blur_changes_more(card):
    d3 = np.abs(rb.gaussian_blur(card, 3).astype(int) - card).mean()
    d6 = np.abs(rb.gaussian_blur(card, 6).astype(int) - card).mean()
    assert d6 > d3


def test_distortion_labels_unique():
    labels = [d.label for d in rb.DISTORTIONS]
    assert len(labels) == len(set(labels))
    assert labels[0] == "none"


@pytest.mark.parametrize("card_type,has_hp,expected", [
    ("Fire", True, "pokemon"),
    ("Colorless", True, "pokemon"),
    ("Supporter", False, "trainer"),
    ("Item", True, "trainer"),               # fossil items carry HP
    ("Trainer", False, "trainer"),            # older EN sets
    ("Trainer - Pokémon Tool", False, "trainer"),  # JP format
    ("Trainer - Stadium", False, "trainer"),
    ("Basic Energy", False, "energy"),
    ("Special Energy", False, "energy"),
    (None, True, "pokemon"),
    (None, False, None),
    ("", False, None),
])
def test_classify_card_type(card_type, has_hp, expected):
    assert rb.classify_card_type(card_type, has_hp) == expected


def test_product_card_type_reads_en_and_jp_fields():
    en = {"extendedData": [{"name": "Card Type", "value": "Supporter"}]}
    jp = {"extendedData": [{"name": "CardType", "value": "Water"}, {"name": "HP", "value": "70"}]}
    sealed = {"extendedData": []}
    assert rb.product_card_type(en) == "trainer"
    assert rb.product_card_type(jp) == "pokemon"
    assert rb.product_card_type(sealed) is None


def test_language_of():
    assert rb.language_of("en-tcg-1-2") == "en"
    assert rb.language_of("jp-tcg-1-2") == "jp"
    assert rb.language_of("pc-123") is None


def test_stratified_sample_fills_cells_and_is_deterministic():
    ids = [f"{lang}-tcg-1-{i}" for lang in ("en", "jp") for i in range(100)]
    type_of = {cid: ("trainer" if int(cid.rsplit("-", 1)[1]) % 4 == 0 else "pokemon") for cid in ids}
    type_of["en-tcg-1-1"] = "energy"
    calls = []

    def lookup(cid):
        calls.append(cid)
        return type_of[cid]

    a = rb.stratified_sample(ids, lookup, per_stratum=10, seed=3)
    b = rb.stratified_sample(list(reversed(ids)), type_of.get, per_stratum=10, seed=3)
    assert a == b  # order of candidates doesn't matter, only the seed
    for (lang, t), cell in a.items():
        assert len(cell) == 10
        assert all(rb.language_of(c) == lang and type_of[c] == t for c in cell)
    assert "en-tcg-1-1" not in sum(a.values(), [])
    assert len(calls) < len(ids)  # stops looking up types once cells are full


def test_stratified_sample_short_cell():
    ids = ["en-tcg-1-1", "en-tcg-1-2", "jp-tcg-1-1"]
    cells = rb.stratified_sample(ids, lambda c: "pokemon", per_stratum=5)
    assert len(cells[("en", "pokemon")]) == 2
    assert cells[("en", "trainer")] == []


def test_rank_of():
    assert rb.rank_of("b", ["a", "b", "c"]) == 2
    assert rb.rank_of("a", ["a"]) == 1
    assert rb.rank_of("z", ["a", "b"]) == 0


def test_summarize_and_table():
    rows = [
        {"distortion": "none", "rank": 1, "name_match": 1, "language": "en", "card_type": "pokemon"},
        {"distortion": "none", "rank": 1, "name_match": 1, "language": "jp", "card_type": "trainer"},
        {"distortion": "blur (σ=6)", "rank": 3, "name_match": 1, "language": "en", "card_type": "pokemon"},
        {"distortion": "blur (σ=6)", "rank": 0, "name_match": 0, "language": "jp", "card_type": "trainer"},
    ]
    s = rb.summarize(rows)
    assert list(s) == ["none", "blur (σ=6)"]
    assert s["none"]["all"] == {"n": 2, "top1": 1.0, "top5": 1.0, "name1": 1.0}
    assert s["blur (σ=6)"]["all"]["top1"] == 0.0
    assert s["blur (σ=6)"]["all"]["top5"] == 0.5
    assert s["blur (σ=6)"]["en"]["top5"] == 1.0
    assert s["blur (σ=6)"]["trainer"]["name1"] == 0.0

    table = rb.markdown_table(s, "top5", ["all", "en", "missing"], ["All", "EN", "X"])
    lines = table.splitlines()
    assert lines[0] == "| Distortion | All | EN | X |"
    assert lines[3] == "| blur (σ=6) | 50.0% | 100.0% | - |"

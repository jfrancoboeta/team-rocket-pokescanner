"""Grade parsing from slab-label OCR text. No GPU, no data, no network."""
import pytest

from pokescanner.pricing.slab_prices import SlabPriceLookup

# The parsers don't touch instance state, so skip __init__ (it loads data files and
# opens an HTTP/2 client, which needs the optional h2 package).
lookup = SlabPriceLookup.__new__(SlabPriceLookup)

PRISTINE_OCR = 'CGc "certified quaranty coimpatty cristine Chansey Pokemon (2024)'


@pytest.mark.parametrize("text, company, expected", [
    # Already parsed correctly before #11; must not change
    ("PSA GEM MT 10", "PSA", "10"),
    ("PSA MINT 9", "PSA", "9"),
    ("PSA NM-MT 8", "PSA", "8"),
    ("CGC 9.5", "CGC", "9.5"),
    ("CGC MINT+ 9.5", "CGC", "9.5"),
    ("CGC GEM MINT", "CGC", "10"),
    ("CGC PRISTINE 10", "CGC", "10"),
    ("BGS GEM MINT 9.5", "BGS", "9.5"),
    ("BGS PRISTINE 10", "BGS", "10"),
    ("SGC 10 GEM MINT", "SGC", "10"),
    ("TAG 9", "TAG", "9"),
    ("CGC 1o", "CGC", "10"),              # o read for 0
    ("CGC 95", "CGC", "9.5"),             # decimal point dropped
    ("CGC 010", "CGC", "10"),             # stray leading zero
    ("CGC Pikachu 6/100 9", "CGC", "9"),  # card number n/m ignored
    ("CGC GEM MINT 010 Pikachu 5", "CGC", "10"),  # keyword confirms a zero-padded grade
    ("BGS GEM MINT 095 Pikachu 9", "BGS", "9.5"),
    # Misreads fixed in #11
    (PRISTINE_OCR, "CGC", "10"),           # 'cristine' for Pristine, no number read
    ("CGC Pristne", "CGC", "10"),
    ("BGS Pikachu PRISTINE", "BGS", "10"),  # BGS Pristine is a 10
    ("CGC l0", "CGC", "10"),               # lowercase L for 1
    ("CGC NM/MINT", "CGC", "8"),
    ("CGC NM/Mint+", "CGC", "8.5"),
])
def test_detect_grade(text, company, expected):
    assert lookup.detect_grade(text, company=company) == expected


@pytest.mark.parametrize("text, company, expected", [
    ("CGC PRISTINE 10", "CGC", "10P"),
    (PRISTINE_OCR, "CGC", "10P"),
    ("CGC Pristne 10", "CGC", "10P"),
    ("BGS BLACK LABEL 10", "BGS", "10B"),
    ("BGS BLACKLABEL 10", "BGS", "10B"),
    ("BGS BLACK LABEL10", "BGS", "10B"),   # OCR ran words together
    ("BGS BLACK LABEI 10", "BGS", "10B"),  # one-letter misreads still count now that a bare "black" doesn't
    ("BGS BLACK LA8EL 10", "BGS", "10B"),
    ("CGC PRISTINE10", "CGC", "10P"),
    ("BGS BLACK STAR PROMO 9.5", "BGS", None),  # card name, not a Black Label slab
    ("CGC GEM MINT 10", "CGC", None),
    ("PSA PRISTINE", "PSA", None),
])
def test_detect_special_grade(text, company, expected):
    assert lookup.detect_special_grade(text, company) == expected

"""SlabPriceLookup.detect_company on typical slab-label OCR strings (pins current behaviour)."""
import pytest

from pokescanner.pricing.slab_prices import SlabPriceLookup


@pytest.fixture(scope="module")
def lookup():
    # __new__ skips __init__ (HTTP/2 client + data files); detect_company uses no instance state
    return SlabPriceLookup.__new__(SlabPriceLookup)


@pytest.mark.parametrize("text, expected", [
    ("PSA GEM MT 10", "PSA"),
    ("2023 POKEMON SV PSA 10 12345678", "PSA"),
    ("Professional Sports Authenticator", "PSA"),
    ("PSR 9 MINT", "PSA"),
    ("BGS 9.5 GEM MINT", "BGS"),
    ("BECKETT GRADING SERVICES", "BGS"),
    ("8GS 9.5", "BGS"),
    ("CGC 10 PRISTINE", "CGC"),
    ("Certified Guaranty Company", "CGC"),
    ("COC 9.5", "CGC"),
    ("certifiedguaranteed", "CGC"),
    ("SGC 10 GEM", "SGC"),
    ("SPORTSCARD GUARANTY", "SGC"),
    ("5GC 9", "SGC"),
    ("TAG 10 PRISTINE", "TAG"),
    ("TAG GRADING", "TAG"),
])
def test_detect_company(lookup, text, expected):
    assert lookup.detect_company(text) == expected


@pytest.mark.parametrize("text", ["Pikachu Base Set 2000", "Charizard Holo 4/102", "GEM MINT 10", ""])
def test_detect_company_none(lookup, text):
    assert lookup.detect_company(text) is None

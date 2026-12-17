"""Max-bid formula used by the scanner overlay: (market - shipping) * 0.82, no bid when market <= shipping."""
import pytest

from pokescanner.pricing.bidding import format_max_bid

MARGIN = 0.82


@pytest.mark.parametrize("market, shipping, expected", [
    (10.00, 1.00, "$7.38"),
    (100.00, 0.00, "$82.00"),
    (1.01, 1.00, "$0.01"),
    (2.50, 1.00, "$1.23"),
    (5.00, 3.00, "$1.64"),
])
def test_max_bid(market, shipping, expected):
    assert format_max_bid(market, shipping, MARGIN) == expected


@pytest.mark.parametrize("market, shipping", [
    (1.00, 1.00),   # price == shipping
    (0.50, 1.00),   # price < shipping
    (None, 1.00),   # no market price
    (0.0, 1.00),
    (0.0, 0.0),     # free shipping but no price
])
def test_no_bid(market, shipping):
    assert format_max_bid(market, shipping, MARGIN) is None

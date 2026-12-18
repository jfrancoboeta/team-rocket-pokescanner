from typing import Optional


def format_max_bid(market_price: Optional[float], shipping: float, margin: float) -> Optional[str]:
    """Max bid as "$X.XX" = (market - shipping) * margin, or None when there is nothing to bid."""
    if market_price and market_price > shipping:
        return f"${(market_price - shipping) * margin:.2f}"
    return None

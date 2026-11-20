"""
PokéScanner — Price Database (Sub-millisecond Local Price Lookups)

Loads the SQLite price database into an in-memory dictionary at startup
for instant lookups during live recognition.
"""

import json
import sqlite3
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class CardPrice:
    """Price data for a single card variant."""
    card_id: str
    name: str
    set_name: str
    rarity: str
    variant: str
    market_price: Optional[float] = None
    low_price: Optional[float] = None
    high_price: Optional[float] = None
    trend_price: Optional[float] = None
    image_path: Optional[str] = None

    @property
    def display_price(self) -> str:
        if self.market_price:
            return f"${self.market_price:.2f}"
        elif self.trend_price:
            return f"~${self.trend_price:.2f}"
        elif self.low_price:
            return f"${self.low_price:.2f}+"
        return "N/A"


@dataclass
class CardInfo:
    """Complete card information for overlay display."""
    card_id: str
    name: str
    set_id: str
    set_name: str
    local_id: str
    rarity: str
    category: str
    hp: Optional[int] = None
    types: list = field(default_factory=list)
    artist: str = ""
    image_path: str = ""
    image_url: str = ""
    tcgplayer_url: str = ""
    prices: dict = field(default_factory=dict)  # variant → CardPrice


class PriceDB:
    """In-memory price database for instant lookups."""

    def __init__(self, db_path: Optional[Path] = None):
        db_path = db_path or (PROJECT_ROOT / "data" / "prices" / "pokescanner.db")

        if not db_path.exists():
            raise FileNotFoundError(
                f"Database not found at {db_path}. "
                f"Run: python scripts/data/build_db.py"
            )

        # Load everything into memory at startup
        self.cards: dict[str, CardInfo] = {}
        self._load_from_sqlite(db_path)

    def _load_from_sqlite(self, db_path: Path):
        """Load all cards and prices into RAM dictionaries."""
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row

        # Load cards
        for row in conn.execute("SELECT * FROM cards"):
            types = []
            try:
                types = json.loads(row["types"]) if row["types"] else []
            except (json.JSONDecodeError, TypeError):
                pass

            card = CardInfo(
                card_id=row["card_id"],
                name=row["name"],
                set_id=row["set_id"],
                set_name=row["set_name"] or "",
                local_id=row["local_id"] or "",
                rarity=row["rarity"] or "",
                category=row["category"] or "",
                hp=row["hp"],
                types=types,
                artist=row["artist"] or "",
                image_path=row["image_path"] or "",
                image_url=row["image_base_url"] or "",
            )
            self.cards[row["card_id"]] = card

        # Load prices and attach to cards
        for row in conn.execute("SELECT * FROM prices"):
            card_id = row["card_id"]
            if card_id not in self.cards:
                continue

            price = CardPrice(
                card_id=card_id,
                name=self.cards[card_id].name,
                set_name=self.cards[card_id].set_name,
                rarity=self.cards[card_id].rarity,
                variant=row["variant"],
                market_price=row["market_price"],
                low_price=row["low_price"],
                high_price=row["high_price"],
                trend_price=row["trend_price"],
                image_path=self.cards[card_id].image_path,
            )
            self.cards[card_id].prices[row["variant"]] = price

        # Load TCGPlayer direct URLs and product IDs
        self._tcgplayer_pids: dict[str, int] = {}
        try:
            for row in conn.execute("SELECT card_id, product_id, url FROM tcgplayer_links"):
                card_id = row["card_id"]
                if card_id in self.cards and row["url"]:
                    self.cards[card_id].tcgplayer_url = row["url"]
                if row["product_id"]:
                    self._tcgplayer_pids[card_id] = int(row["product_id"])
        except sqlite3.OperationalError:
            pass  # Table doesn't exist yet — run fetch_tcgcsv_prices.py

        conn.close()

    def lookup(self, card_id: str) -> Optional[CardInfo]:
        """Instant O(1) card lookup."""
        return self.cards.get(card_id)

    def get_tcgplayer_pid(self, card_id: str) -> Optional[int]:
        """Get TCGPlayer product ID for a card."""
        return self._tcgplayer_pids.get(card_id)

    def get_best_price(self, card_id: str) -> Optional[CardPrice]:
        """Get the most relevant price for a card (prefer market > trend > low)."""
        card = self.cards.get(card_id)
        if not card or not card.prices:
            return None

        # Prefer: holofoil > normal > reverseHolofoil > any variant with a price
        for variant in ["holofoil", "normal", "reverseHolofoil", "1stEditionHolofoil"]:
            if variant in card.prices and card.prices[variant].market_price:
                return card.prices[variant]

        # Return first variant that has any price
        for price in card.prices.values():
            if price.market_price or price.trend_price or price.low_price:
                return price

        return None

    def get_all_variant_prices(self, card_id: str) -> list[CardPrice]:
        """Get prices for all known variants of a card."""
        card = self.cards.get(card_id)
        if not card:
            return []
        return list(card.prices.values())

    @property
    def total_cards(self) -> int:
        return len(self.cards)

    @property
    def cards_with_prices(self) -> int:
        return sum(1 for c in self.cards.values() if c.prices)
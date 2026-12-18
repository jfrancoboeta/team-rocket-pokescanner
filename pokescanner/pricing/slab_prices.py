"""
PokéScanner — Graded Card (Slab) Price Lookup

Uses PriceCharting mapping to fetch graded prices when a slab is detected.

Flow:
  1. CLIP identifies card → get TCGPlayer product ID
  2. Lookup pricecharting_mapping.json → get PriceCharting ID
  3. Fetch PriceCharting page → parse all graded prices
  4. Return prices for detected company + grade

Usage:
  from pokescanner.pricing.slab_prices import SlabPriceLookup
  slab = SlabPriceLookup()
  prices = slab.get_graded_prices(tcgplayer_pid=610510)
  # Returns: {"PSA 10": "$982.86", "CGC 10": "$425.00", ...}
"""

import json
import re
import time
import random
from pathlib import Path
from typing import Optional

import httpx
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MAPPING_PATH = PROJECT_ROOT / "data" / "prices" / "pricecharting_mapping.json"
CACHE_PATH = PROJECT_ROOT / "data" / "prices" / "slab_price_cache.json"


class PriceChartingError(Exception):
    """Raised when PriceCharting returns a non-200 HTTP response."""
    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__(f"PriceCharting HTTP {status_code}")

# Grade name mapping
GRADE_NAMES = {
    "10": "Gem Mint",
    "9.5": "Mint+",
    "9": "Mint",
    "8": "NM-MT",
    "7": "Near Mint",
    "6": "EX-MT",
    "5": "Excellent",
    "4": "VG-EX",
    "3": "Very Good",
    "2": "Good",
    "1": "Poor",
}

# Company aliases — OCR might read full names or abbreviations
COMPANY_ALIASES = {
    # PSA
    "psa": "PSA", "professional sports authenticator": "PSA",
    # CGC
    "cgc": "CGC", "certified guaranty company": "CGC",
    "certified guarantee company": "CGC",
    # BGS / Beckett
    "bgs": "BGS", "beckett": "BGS", "beckett grading": "BGS",
    "beckett grading services": "BGS",
    # SGC
    "sgc": "SGC", "sportscard guaranty": "SGC",
    # TAG
    "tag": "TAG", "tag grading": "TAG",
    # ACE
    "ace": "ACE", "ace grading": "ACE",
}

# Map company + grade to PriceCharting label format
GRADE_LABEL_MAP = {
    ("PSA", "10"): "PSA 10",
    ("PSA", "9"): "Grade 9",
    ("PSA", "9.5"): "Grade 9.5",
    ("PSA", "8"): "Grade 8",
    ("PSA", "7"): "Grade 7",
    ("PSA", "6"): "Grade 6",
    ("PSA", "5"): "Grade 5",
    ("PSA", "4"): "Grade 4",
    ("PSA", "3"): "Grade 3",
    ("PSA", "2"): "Grade 2",
    ("PSA", "1"): "Grade 1",
    ("CGC", "10"): "CGC 10",
    ("CGC", "9.5"): "Grade 9.5",
    ("CGC", "9"): "Grade 9",
    ("CGC", "8"): "Grade 8",
    ("CGC", "7"): "Grade 7",
    ("CGC", "6"): "Grade 6",
    ("CGC", "5"): "Grade 5",
    ("CGC", "4"): "Grade 4",
    ("CGC", "3"): "Grade 3",
    ("CGC", "2"): "Grade 2",
    ("CGC", "1"): "Grade 1",
    ("CGC", "10P"): "CGC 10 Pristine",
    ("BGS", "10"): "BGS 10",
    ("BGS", "10B"): "BGS 10 Black",
    ("BGS", "9.5"): "Grade 9.5",
    ("BGS", "9"): "Grade 9",
    ("BGS", "8"): "Grade 8",
    ("BGS", "7"): "Grade 7",
    ("BGS", "6"): "Grade 6",
    ("BGS", "5"): "Grade 5",
    ("SGC", "10"): "SGC 10",
    ("SGC", "9.5"): "Grade 9.5",
    ("SGC", "9"): "Grade 9",
    ("SGC", "8"): "Grade 8",
    ("SGC", "7"): "Grade 7",
    ("TAG", "10"): "TAG 10",
    ("TAG", "9"): "Grade 9",
    ("ACE", "10"): "ACE 10",
    ("ACE", "9"): "Grade 9",
}

# Labels that command a significant premium over their grade peers — excluded from estimates
_PREMIUM_GRADE_LABELS = {"PSA 10", "CGC 10 Pristine", "BGS 10 Black"}

# ── Grade normalization helpers ───────────────────────────────────────────────

# OCR commonly drops/misreads the decimal point in half-grades
_HALF_GRADE_MAP = {
    # Decimal dropped (e.g. "9.5" → "95" when OCR misses the dot)
    "95": "9.5", "85": "8.5", "75": "7.5", "65": "6.5", "55": "5.5",
}

# Common single-character misreads for 10 (compared after .upper(), so l0/lO → L0)
_TEN_TYPOS = {"IO", "L0", "1O", "I0"}

_VALID_GRADES = {"10", "9.5", "9", "8.5", "8", "7.5", "7", "6.5", "6", "5.5", "5", "4", "3", "2", "1.5", "1"}


def _normalize_grade_text(raw: str) -> str:
    """Clean up common OCR artifacts in a grade string."""
    t = raw.strip()
    # Strip surrounding punctuation/brackets/noise (e.g. "1o]" → "1o", "[10]" → "10")
    t = re.sub(r'^[^A-Za-z0-9]+|[^A-Za-z0-9.,]+$', '', t)
    # 'o'/'O' adjacent to a digit is a misread '0' (e.g. "1o" → "10", "0o5" → "005")
    t = re.sub(r'(?<=\d)[oO]', '0', t)
    t = re.sub(r'[oO](?=\d)', '0', t)
    # "9 5" or "9,5" → "9.5"  (space/comma as decimal separator)
    t = re.sub(r'^(\d)[,\s](\d)$', r'\1.\2', t)
    # "9.S" or "9.s" → "9.5"  (S misread as 5)
    t = re.sub(r'^(\d)\.[Ss]$', r'\1.5', t)
    return t


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _has_word(text: str, word: str, max_dist: int = 0) -> bool:
    """True if text contains word (lowercase, no spaces), ignoring case.

    Spaces and punctuation are ignored, so OCR that runs words together still
    matches ('PRISTINE10', 'BLACK LABEL' for 'blacklabel'). With max_dist > 0, one
    OCR word, or two neighbouring words joined, may also be up to max_dist edits off
    ('cristine', 'BLACK LABEI'). Keep max_dist for long words only: one edit on
    MINT or GEM matches unrelated text.
    """
    t = text.lower()
    if word in re.sub(r'[^a-z0-9]', '', t):
        return True
    if max_dist <= 0:
        return False
    words = re.findall(r'[a-z0-9]+', t)
    pieces = words + [a + b for a, b in zip(words, words[1:])]
    return any(_edit_distance(w, word) <= max_dist for w in pieces)


def _parse_grade_token(token: str) -> Optional[str]:
    """Return a valid grade string from a single token, or None."""
    t = token.strip().upper()
    # Direct hit
    if token in _VALID_GRADES:
        return token
    # Known ten-typos
    if t in _TEN_TYPOS:
        return "10"
    # Zero-stripping: handles OCR artifacts where leading/trailing zeros are added.
    # "010" → "10", "095" → "9.5" (via HALF_GRADE_MAP), "100" → "10".
    # Only applied to pure-digit tokens of 2-3 chars to avoid card number false positives.
    ts = token.strip()
    if ts.isdigit() and 2 <= len(ts) <= 3:
        no_leading = ts.lstrip("0") or "0"
        if no_leading != ts:
            if no_leading in _VALID_GRADES:
                return no_leading
            if no_leading in _HALF_GRADE_MAP:
                return _HALF_GRADE_MAP[no_leading]
        if len(ts) == 3 and ts.endswith("0") and not ts.startswith("0"):
            no_trail = ts[:-1]
            if no_trail in _VALID_GRADES:
                return no_trail
            if no_trail in _HALF_GRADE_MAP:
                return _HALF_GRADE_MAP[no_trail]
    # Missing decimal: "95" → "9.5"
    if token in _HALF_GRADE_MAP:
        return _HALF_GRADE_MAP[token]
    # Decimal grade with trailing artifact digit (e.g. "9.51" → "9.5", "8.51" → "8.5")
    # Only strip when a decimal is present — prevents "93" → "9" false positive
    m2 = re.match(r'^(\d{1,2}[.,]\d)\d+$', token.strip())
    if m2:
        candidate = _normalize_grade_text(m2.group(1))
        if candidate in _VALID_GRADES:
            return candidate
    # Strip surrounding letter noise from token (e.g. "I10" → "10", "E6" → "6")
    # Sub-token splitting in detect_grade ensures the grade with the largest bbox wins,
    # so false positives here are outcompeted by the real grade rather than filtered out.
    m = re.fullmatch(r'[A-Za-z]*(\d{1,2}(?:[.,]\d)?)[A-Za-z]*', token.strip())
    if m:
        candidate = _normalize_grade_text(m.group(1))
        if candidate in _VALID_GRADES:
            return candidate
        if candidate in _HALF_GRADE_MAP:
            return _HALF_GRADE_MAP[candidate]
    return None


def _grade_floor(grade: str) -> str:
    """Floor .5 grades (except 9.5) to nearest whole number for PriceCharting lookup.

    PriceCharting lists Grade 9.5 as a real entry but not 8.5, 7.5, etc.
    Special variants (10B, 10P) and whole grades are returned as-is.
    """
    if grade in ("10B", "10P", "10", "9.5"):
        return grade
    try:
        val = float(grade)
        if val != int(val):
            return str(int(val))
    except ValueError:
        pass
    return grade


USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
]


def _keyword_grade(t_upper: str, co: str) -> Optional[str]:
    """Map grade-name keywords to a numeric grade string.

    Used as both the non-PSA fallback (when no numeric token found) and as a
    tiebreaker when multiple numeric tokens are present (OCR artifacts).
    """
    if co in ("CGC", "BGS") and _has_word(t_upper, "pristine", 1):       return "10"
    if re.search(r'GEM\s*M(?:INT|T)', t_upper):
        return "9.5" if co == "BGS" else "10"
    if re.search(r'NM\s*[-–/]\s*M(?:IN)?T\s*[+＋]', t_upper):              return "8.5"
    if re.search(r'NM\s*[-–/]\s*M(?:IN)?T', t_upper):                      return "8"
    if re.search(r'NEAR\s+MINT', t_upper):                                  return "7"
    if re.search(r'(?<!\w)MINT\s*[+＋]|(?<!\w)MINT\s*PLUS', t_upper):     return "9.5"
    if re.search(r'\bMINT\b', t_upper):                                     return "9"
    if re.search(r'EX\s*[-–]\s*MT', t_upper):                              return "6"
    if re.search(r'\bEXCELLENT\b', t_upper):                               return "5"
    if re.search(r'VG\s*[-–]\s*EX', t_upper):                              return "4"
    if re.search(r'VERY\s+GOOD', t_upper):                                  return "3"
    if re.search(r'\bGOOD\b', t_upper):                                     return "2"
    if re.search(r'\bFAIR\b', t_upper):                                     return "1.5"
    if re.search(r'\bPOOR\b', t_upper):                                     return "1"
    return None


class SlabPriceLookup:
    """Fetches graded card prices from PriceCharting."""

    def __init__(self):
        import threading
        self.mapping = {}
        self.cache = {}  # pid -> {prices, timestamp}
        self.cache_ttl = 86400  # 24-hour cache — prices don't change intraday
        self._fetch_lock = threading.Lock()  # serialise concurrent fetches for same key

        # Load mapping
        if MAPPING_PATH.exists():
            with open(MAPPING_PATH) as f:
                self.mapping = json.load(f)
            print(f"  [SLAB] Loaded {len(self.mapping):,} PriceCharting mappings")

        # Load persistent cache
        if CACHE_PATH.exists():
            try:
                with open(CACHE_PATH) as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}

        self.session = httpx.Client(
            http2=True,
            follow_redirects=True,
            timeout=10.0,
            headers={
                "User-Agent": random.choice(USER_AGENTS),
                "Accept": "text/html",
            },
        )
        self.last_request = 0

    def has_mapping(self, tcgplayer_pid: int) -> bool:
        """Check if we have a PriceCharting mapping for this TCGPlayer product."""
        return str(tcgplayer_pid) in self.mapping

    def get_variants(self, tcgplayer_pid: int) -> dict:
        """Return the variants dict for a card, e.g. {"reverse_holo": {...}, "holo": {...}}."""
        entry = self.mapping.get(str(tcgplayer_pid))
        if entry:
            return entry.get("variants", {})
        return {}

    def get_pricecharting_id(self, tcgplayer_pid: int,
                             variant: Optional[str] = None) -> Optional[int]:
        """Get PriceCharting ID from TCGPlayer product ID.

        Args:
            tcgplayer_pid: TCGPlayer product ID
            variant: Optional variant type key, e.g. "reverse_holo", "holo", "cosmos_holo".
                     If given and found, returns the variant's PC ID; otherwise falls back
                     to the base card's PC ID.
        """
        entry = self.mapping.get(str(tcgplayer_pid))
        if not entry:
            return None
        if variant:
            variant_entry = entry.get("variants", {}).get(variant)
            if variant_entry:
                return variant_entry.get("pricecharting_id")
        return entry.get("pricecharting_id")

    def get_pricecharting_url(self, tcgplayer_pid: int,
                              variant: Optional[str] = None) -> Optional[str]:
        """Get direct PriceCharting URL for a card (or specific variant)."""
        pc_id = self.get_pricecharting_id(tcgplayer_pid, variant=variant)
        if pc_id:
            return f"https://www.pricecharting.com/game/{pc_id}"
        return None

    def fetch_graded_prices(self, tcgplayer_pid: int,
                            variant: Optional[str] = None) -> Optional[dict]:
        """Fetch all graded prices for a card from PriceCharting.

        Returns dict like:
        {
            "card_name": "Charizard ex #6",
            "prices": {
                "Ungraded": {"price": 7.44, "display": "$7.44"},
                "Grade 9": {"price": 21.70, "display": "$21.70"},
                "PSA 10": {"price": 89.50, "display": "$89.50"},
                ...
            },
            "url": "https://www.pricecharting.com/game/1234567",
            "timestamp": 1234567890.0,
        }
        """
        cache_key = f"{tcgplayer_pid}:{variant}" if variant else str(tcgplayer_pid)

        # Fast path — no lock needed for read
        if cache_key in self.cache:
            cached = self.cache[cache_key]
            if time.time() - cached.get("timestamp", 0) < self.cache_ttl:
                return cached

        # Serialise the HTTP fetch so two parallel threads for the same key
        # don't both fire network requests — the second thread waits then hits cache.
        with self._fetch_lock:
            # Re-check inside the lock (first thread may have just filled it)
            if cache_key in self.cache:
                cached = self.cache[cache_key]
                if time.time() - cached.get("timestamp", 0) < self.cache_ttl:
                    return cached

            # ── HTTP fetch (inside lock to prevent duplicate requests) ──
            pc_id = self.get_pricecharting_id(tcgplayer_pid, variant=variant)
            if not pc_id:
                return None

            url = f"https://www.pricecharting.com/game/{pc_id}"

            try:
                resp = self.session.get(url)
                self.last_request = time.time()

                if resp.status_code != 200:
                    return {"_error": f"HTTP {resp.status_code}", "prices": {}}

                html = resp.text
                soup = BeautifulSoup(html, "html.parser")

                card_name = ""
                h1 = soup.find("h1")
                if h1:
                    card_name = h1.get_text(strip=True)

                prices = {}
                price_div = soup.find("div", id="full-prices")
                if price_div:
                    table = price_div.find("table")
                    if table:
                        for row in table.find_all("tr"):
                            cells = row.find_all("td")
                            if len(cells) >= 2:
                                label = cells[0].get_text(strip=True)
                                price_text = cells[1].get_text(strip=True)
                                price_val = None
                                if price_text and price_text != "-":
                                    try:
                                        price_val = float(
                                            price_text.replace("$", "").replace(",", ""))
                                    except ValueError:
                                        pass
                                prices[label] = {
                                    "price": price_val,
                                    "display": price_text if price_text != "-" else None,
                                }

                sales_count = None
                sales_el = soup.find("span", class_="sales-count")
                if sales_el:
                    try:
                        sales_count = int(re.sub(r'[^\d]', '', sales_el.get_text()))
                    except ValueError:
                        pass

                result = {
                    "card_name": card_name,
                    "prices": prices,
                    "url": str(resp.url),
                    "sales_count": sales_count,
                    "pop": None,
                    "timestamp": time.time(),
                }
                self.cache[cache_key] = result
                self._save_cache()
                return result

            except Exception as e:
                print(f"  [SLAB] Fetch error for pid {tcgplayer_pid}: {e}")
                return None

    def get_price_for_grade(self, graded_prices: dict, company: str, grade: str) -> Optional[dict]:
        """Get the specific price for a company+grade combo.

        Args:
            graded_prices: Result from fetch_graded_prices()
            company: "PSA", "CGC", "BGS", "SGC", "TAG", "ACE"
            grade: "10", "9.5", "9", "8", etc. or "10B" for BGS Black, "10P" for CGC Pristine

        Returns:
            {"price": 89.50, "display": "$89.50", "label": "PSA 10", "grade_name": "Gem Mint"}
        """
        if not graded_prices or "prices" not in graded_prices:
            return None

        prices = graded_prices["prices"]

        # Floor .5 grades — PriceCharting only lists whole-number grades
        # (9.5 → 9, 8.5 → 8, etc.). Special 10 variants kept as-is.
        lookup_grade = _grade_floor(grade)

        label_key = (company.upper(), lookup_grade)
        label = GRADE_LABEL_MAP.get(label_key)

        grade_num = lookup_grade.replace("B", "").replace("P", "")

        if label and label in prices:
            entry = prices[label]
            if entry["price"] is not None:
                return {
                    "price": entry["price"],
                    "display": entry["display"],
                    "label": label,
                    "grade_name": GRADE_NAMES.get(grade_num, ""),
                }

        # Fallback: try generic grade label
        generic_labels = [
            f"Grade {lookup_grade}",
            f"{company.upper()} {lookup_grade}",
        ]
        for lbl in generic_labels:
            if lbl in prices and prices[lbl]["price"] is not None:
                return {
                    "price": prices[lbl]["price"],
                    "display": prices[lbl]["display"],
                    "label": lbl,
                    "grade_name": GRADE_NAMES.get(grade_num, ""),
                }

        return None

    def estimate_price_for_grade(self, graded_prices: dict, grade: str) -> Optional[dict]:
        """Estimate price when the specific company's price is unavailable.

        Takes the median of all non-premium company prices for the same grade.
        PSA 10, CGC 10 Pristine, and BGS 10 Black are excluded because they
        command significant premiums over standard 10s.

        Returns dict with is_estimate=True, or None if no data available.
        """
        if not graded_prices or "prices" not in graded_prices:
            return None

        prices = graded_prices["prices"]
        lookup_grade = _grade_floor(grade)
        grade_num = lookup_grade.replace("B", "").replace("P", "")

        # Collect all labels for this grade that aren't premium
        # Note: grade 10 has only brand-specific labels (PSA 10, CGC 10, etc.) — no generic "Grade 10"
        # For grades 9 and below, GRADE_LABEL_MAP already covers "Grade X" via shared labels
        target_labels = {
            label for (_, g), label in GRADE_LABEL_MAP.items()
            if g == lookup_grade and label not in _PREMIUM_GRADE_LABELS
        }

        values = [
            prices[lbl]["price"]
            for lbl in target_labels
            if lbl in prices and prices[lbl]["price"] is not None
        ]

        if not values:
            return None

        values.sort()
        mid = len(values) // 2
        median = (values[mid - 1] + values[mid]) / 2 if len(values) % 2 == 0 else values[mid]

        return {
            "price": median,
            "display": f"~${median:.2f}",
            "label": f"Est. {lookup_grade} (median of {len(values)})",
            "grade_name": GRADE_NAMES.get(grade_num, ""),
            "is_estimate": True,
            "sample_size": len(values),
        }

    def detect_company(self, text: str) -> Optional[str]:
        """Detect grading company from OCR text with fuzzy matching.

        Handles OCR typos like:
          - "COC" → CGC, "PSR" → PSA, "8GS" → BGS
          - "certifiedguaranteed" → CGC (no spaces)
          - "Professional Sports Auth" → PSA (partial)
        """
        text_lower = text.lower().strip()

        # Exact alias match first (fastest)
        for alias, company in COMPANY_ALIASES.items():
            if alias in text_lower:
                return company

        # Common OCR misreads (hardcoded for speed)
        ocr_typos = {
            "coc": "CGC", "ccc": "CGC", "cqc": "CGC", "c6c": "CGC",
            "cgc": "CGC", "cge": "CGC",
            "psr": "PSA", "p5a": "PSA", "psa": "PSA", "ps4": "PSA",
            "p$a": "PSA", "rsa": "PSA",
            "8gs": "BGS", "bcs": "BGS", "bg5": "BGS", "bqs": "BGS",
            "b6s": "BGS", "bos": "BGS",
            "s6c": "SGC", "sqc": "SGC", "5gc": "SGC",
            "tac": "TAG", "ta6": "TAG", "t4g": "TAG",
            "4ce": "ACE", "ac3": "ACE",
        }
        # Check 3-char windows in text for typo matches
        for i in range(len(text_lower) - 2):
            chunk = text_lower[i:i+3]
            if chunk in ocr_typos:
                return ocr_typos[chunk]

        # Fuzzy match: check if any word is close to a company name
        words = re.split(r'[\s,./\-]+', text_lower)
        companies_short = {"psa": "PSA", "cgc": "CGC", "bgs": "BGS",
                           "sgc": "SGC", "tag": "TAG", "ace": "ACE"}
        for word in words:
            if len(word) < 2:
                continue
            for abbr, company in companies_short.items():
                # Allow 1 char difference for 3-char abbreviations
                if len(word) == 3 and sum(a != b for a, b in zip(word, abbr)) <= 1:
                    return company

        # Partial long-name match (handles "certifiedguarantee" without spaces)
        squished = text_lower.replace(" ", "")
        if "certif" in squished and ("guarant" in squished or "guaran" in squished):
            return "CGC"
        if "professional" in squished and "sport" in squished:
            return "PSA"
        if "beckett" in squished or "bcckett" in squished:
            return "BGS"
        if "sportscard" in squished:
            return "SGC"

        return None

    def detect_grade(
        self,
        text: str,
        company: str = None,
    ) -> Optional[str]:
        """Detect grade number from OCR text (GOT-OCR 2.0 output).

        Args:
            text: full OCR text from slab label
            company: grading company — enables company-specific keyword matching

        Returns grade as string ("10", "9.5", "9", etc.) or None.
        """
        t_upper = text.upper()
        co = (company or "").upper()

        # Strip card-number patterns (e.g. "6/100") to avoid false grade tokens
        clean = re.sub(r'\b\d+/\d+\b', '', text)
        normalized = _normalize_grade_text(clean)

        # ── Non-PSA: numeric grade is authoritative — read it directly ────────
        # CGC, BGS, SGC, TAG always print the grade as a number on the label.
        # Parse it first; fall back to keywords only if no number found.
        if co != "PSA":
            candidates = []
            for token in re.split(r'[\s/|,]+', normalized):
                g = _parse_grade_token(token)
                if g:
                    candidates.append(g)

            if candidates:
                if len(candidates) == 1:
                    return candidates[0]
                # Multiple numeric tokens — OCR artifacts can sneak in a stray digit
                # before the real grade.  Use keywords to pick the corroborated one.
                kw = _keyword_grade(t_upper, co)
                if kw and kw in candidates:
                    return kw
                # No keyword corroboration — prefer the last candidate: grade numbers
                # appear later in label text flow (after company name / card info).
                return candidates[-1]

            # Keyword fallback — fires when OCR reads label text but misses the number.
            return _keyword_grade(t_upper, co)

        # ── PSA: grade names are authoritative — keywords first ───────────────
        kw = _keyword_grade(t_upper, co)
        if kw:
            return kw
        # PSA numeric fallback
        for token in re.split(r'[\s/|,]+', normalized):
            grade = _parse_grade_token(token)
            if grade:
                return grade
        return None

    def detect_special_grade(self, text: str, company: str) -> Optional[str]:
        """Detect special grade variants like BGS Black Label or CGC Pristine.

        Both tolerate one OCR edit ('cristine', 'BLACK LABEI'). BGS needs the phrase
        'black label': a bare 'black' also appears in card names (Black Star Promo).
        """
        if company == "BGS":
            if _has_word(text, "blacklabel", 1):
                return "10B"
        elif company == "CGC":
            if _has_word(text, "pristine", 1):
                return "10P"

        return None

    def _fetch_pop(self, game_url: str) -> Optional[dict]:
        """Fetch VGPC.pop_price_data from /pop/item/ page for a game URL."""
        pop_url = game_url.replace("/game/", "/pop/item/")
        if pop_url == game_url:
            return None

        try:
            resp = self.session.get(pop_url)
            self.last_request = time.time()

            if resp.status_code != 200:
                return None

            m = re.search(r'VGPC\.pop_price_data\s*=\s*(\{[^;]+\})', resp.text)
            if not m:
                return None

            return json.loads(m.group(1))

        except Exception as e:
            print(f"  [SLAB] Pop fetch error: {e}")
            return None

    def get_pop_info(
        self, graded_prices: dict, company: str, grade: str
    ) -> Optional[dict]:
        """Return population info as {"count": int, "label": str, "is_total": bool}.

        For PSA/CGC: company-specific count at that grade.
        For BGS/SGC/TAG/ACE: PriceCharting has no per-company breakdown, so returns
        the sum of PSA+CGC at the same grade as a proxy total (is_total=True).
        """
        pop_data = graded_prices.get("pop") if graded_prices else None
        if not pop_data:
            return None

        floored = _grade_floor(grade.replace("B", "").replace("P", ""))
        g = 9 if floored == "9.5" else None
        if g is None:
            try:
                g = int(float(floored))
            except ValueError:
                return None

        if g < 1 or g > 10:
            return None

        company_key = company.lower()
        arr = pop_data.get(company_key)
        if isinstance(arr, list) and len(arr) >= 10:
            return {"count": arr[g - 1], "label": f"{company} {floored}", "is_total": False}

        # Non-PSA/CGC fallback: sum available company arrays
        total = 0
        for key in ("psa", "cgc"):
            a = pop_data.get(key, [])
            if isinstance(a, list) and len(a) >= 10:
                total += a[g - 1]
        return {"count": total, "label": f"Total grade {floored}", "is_total": True}

    def get_population_for_grade(
        self, graded_prices: dict, company: str, grade: str
    ) -> Optional[int]:
        """Get population count for a specific company + grade from graded_prices.

        Args:
            graded_prices: Result from fetch_graded_prices() — pop data is embedded
            company: "PSA" or "CGC" (only ones tracked by PriceCharting)
            grade: grade string — .5 grades (except 9.5) are floored automatically

        Returns:
            Population count integer, or None if not available.
        """
        pop_data = graded_prices.get("pop") if graded_prices else None
        if not pop_data:
            return None

        company_key = company.lower()
        if company_key not in pop_data:
            return None

        floored = _grade_floor(grade.replace("B", "").replace("P", ""))
        # 9.5 maps to grade 9 slot in the population array (index 8)
        if floored == "9.5":
            g = 9
        else:
            try:
                g = int(float(floored))
            except ValueError:
                return None

        if g < 1 or g > 10:
            return None

        arr = pop_data[company_key]
        if len(arr) < 10:
            return None

        return arr[g - 1]

    def get_ungraded_price(self, tcgplayer_pid: int) -> Optional[dict]:
        """Return the ungraded market price from PriceCharting for a card.

        Used as a fallback when TCGCSV has no price for the card.
        Returns {"price": float, "display": str} or None.
        """
        graded_prices = self.fetch_graded_prices(tcgplayer_pid)
        if not graded_prices:
            return None
        entry = graded_prices.get("prices", {}).get("Ungraded", {})
        if entry and entry.get("price") is not None:
            return {"price": entry["price"], "display": entry["display"]}
        return None

    def fetch_pc_ungraded_price(self, pc_id: int) -> Optional[dict]:
        """Fetch ungraded price directly by PriceCharting ID (no TCGPlayer mapping needed).

        Used for pc- cards that have no TCGPlayer equivalent.
        Returns {"price": float, "display": str, "url": str} or None.
        """
        cache_key = f"pc-direct-{pc_id}"

        with self._fetch_lock:
            if cache_key in self.cache:
                cached = self.cache[cache_key]
                if time.time() - cached.get("timestamp", 0) < self.cache_ttl:
                    entry = cached.get("prices", {}).get("Ungraded", {})
                    if entry and entry.get("price") is not None:
                        return {"price": entry["price"], "display": entry["display"],
                                "url": cached.get("url", "")}

            url = f"https://www.pricecharting.com/game/{pc_id}"
            try:
                resp = self.session.get(url)
                self.last_request = time.time()
                if resp.status_code != 200:
                    return None

                soup = BeautifulSoup(resp.text, "html.parser")
                prices = {}
                price_div = soup.find("div", id="full-prices")
                if price_div:
                    table = price_div.find("table")
                    if table:
                        for row in table.find_all("tr"):
                            cells = row.find_all("td")
                            if len(cells) >= 2:
                                label = cells[0].get_text(strip=True)
                                price_text = cells[1].get_text(strip=True)
                                price_val = None
                                if price_text and price_text != "-":
                                    try:
                                        price_val = float(
                                            price_text.replace("$", "").replace(",", ""))
                                    except ValueError:
                                        pass
                                prices[label] = {"price": price_val,
                                                 "display": price_text if price_text != "-" else None}

                result = {"prices": prices, "url": str(resp.url), "timestamp": time.time()}
                self.cache[cache_key] = result
                self._save_cache()

                entry = prices.get("Ungraded", {})
                if entry and entry.get("price") is not None:
                    return {"price": entry["price"], "display": entry["display"],
                            "url": str(resp.url)}
                return None

            except Exception as e:
                print(f"  [SLAB] PC direct fetch error for pc_id {pc_id}: {e}")
                return None

    def _save_cache(self):
        """Save price cache to disk."""
        try:
            # Only keep recent entries
            now = time.time()
            fresh = {k: v for k, v in self.cache.items()
                     if now - v.get("timestamp", 0) < 86400}  # 24h
            with open(CACHE_PATH, "w") as f:
                json.dump(fresh, f)
        except Exception:
            pass


# ── Quick test ──
if __name__ == "__main__":
    import sys
    slab = SlabPriceLookup()

    # Test with a known card
    test_pids = [610510, 451396, 118336]  # Espeon ex, Lugia VSTAR, Ash Greninja
    for pid in test_pids:
        print(f"\n--- TCGPlayer PID: {pid} ---")
        pc_id = slab.get_pricecharting_id(pid)
        if not pc_id:
            print(f"  No PriceCharting mapping found")
            continue

        print(f"  PriceCharting ID: {pc_id}")
        print(f"  URL: https://www.pricecharting.com/game/{pc_id}")

        result = slab.fetch_graded_prices(pid)
        if result:
            print(f"  Card: {result['card_name']}")
            print(f"  Prices:")
            for label, info in result["prices"].items():
                if info["display"]:
                    print(f"    {label:20s} {info['display']}")

            # Test specific lookup
            for company in ["PSA", "CGC", "BGS"]:
                p = slab.get_price_for_grade(result, company, "10")
                if p:
                    print(f"  {company} 10: {p['display']} ({p['grade_name']})")
        else:
            print(f"  Failed to fetch prices")
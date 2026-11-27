"""Structured filters extracted from the customer's question with plain code.

Why code and not the LLM: the brief allows exactly one LLM call per question, and that call writes the
answer. Regex plus a small glossary is deterministic, unit-tested (tests/test_filters.py), free and instant.

Interface:
    extract_filters("I need a thermo-ash board at least three metres long")
        -> {"wood": "Thermoesche", "category": "Terrassendielen Holz", "min_length_mm": 3000}
    article_matches(article, filters) -> True / False
"""
import re
from functools import cache

from catalog import PROMOTION_LABEL, load_articles
from text import normalize

# Spoken term (normalized: lowercase, no accents) -> German term as it appears in shop names and species.
# English and German, plus French and Italian for the shop's other languages.
WOOD_GLOSSARY = {
    # English / German
    "thermo ash": "Thermoesche", "thermoash": "Thermoesche", "thermoesche": "Thermoesche",
    "thermo esche": "Thermoesche", "thermo pine": "Thermokiefer", "thermokiefer": "Thermokiefer",
    "ash": "Esche", "esche": "Esche", "pine": "Kiefer", "kiefer": "Kiefer",
    "larch": "Lärche", "larche": "Lärche", "ipe": "Ipé", "teak": "Teak",
    "douglas fir": "Douglasie", "douglas": "Douglasie", "douglasie": "Douglasie",
    "robinia": "Robinie", "black locust": "Robinie", "robinie": "Robinie",
    "acacia": "Akazie", "akazie": "Akazie", "accoya": "Accoya", "kebony": "Kebony",
    "sipo": "Sipo", "swiss stone pine": "Arve", "arolla": "Arve", "arve": "Arve",
    "oak": "Eiche", "eiche": "Eiche", "bamboo": "Bambus", "bambus": "Bambus",
    # French
    "meleze": "Lärche", "thermo frene": "Thermoesche", "frene": "Esche", "pin": "Kiefer", "chene": "Eiche",
    "robinier": "Robinie", "teck": "Teak", "arolle": "Arve", "bambou": "Bambus",
    # Italian
    "larice": "Lärche", "frassino termotrattato": "Thermoesche", "frassino": "Esche", "pino cembro": "Arve",
    "cirmolo": "Arve", "pino": "Kiefer", "quercia": "Eiche", "tek": "Teak", "bambu": "Bambus",
}

# Shop category -> words a customer uses for it (English, German, French, Italian)
CATEGORY_WORDS = {
    "Terrassendielen Holz": r"decking|deck boards?|boards?|planks?|terrassendielen?|dielen?|brett(er)?"
                            r"|lames?|planches?|doghe|tavole|listoni",
    "Terrassen-Unterkonstruktionen": r"sub ?structures?|joists?|bearers?|battens?|frame|framing|profiles?|rails?"
                                     r"|unterkonstruktion(en)?|lagerholz|sous structures?|lambourdes?"
                                     r"|sottostrutture?|magatelli",
}

PROMOTION_WORDS = (r"promotions?|promo|on sale|sale|discount(ed)?|special offers?|deals?"
                   r"|aktion(en)?|angebot(e)?|rabatt|reduziert")

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eins": 1, "zwei": 2, "drei": 3, "vier": 4, "funf": 5, "sechs": 6,
    "sieben": 7, "acht": 8, "neun": 9, "zehn": 10,
}
NUMBER = r"(\d+(?:[.,]\d+)?|" + "|".join(NUMBER_WORDS) + ")"
LENGTH_UNIT = r"(mm|millimet(?:er|re)s?|cm|zentimeter|centimet(?:er|re)s?|m|meters?|metres?)\b"

TERRACE_WORDS = r"terrace|deck|patio|balcony|terrasse|balkon|terrazza|balcone"

# "at least 3 m", "mindestens drei Meter", "3 metres long". A "4-metre terrace" or "4 m long terrace" is the
# size of the project, not of a board (project.py handles it), so it deliberately does not match.
MIN_LENGTH_PATTERNS = [
    rf"(?:at least|minimum(?: of)?|min|no shorter than|longer than|more than|over|"
    rf"mindestens|minimal|langer als|uber|ab)\s+{NUMBER}\s*{LENGTH_UNIT}",
    rf"{NUMBER}\s*{LENGTH_UNIT}\s+(?:long|or longer|or more|lang|oder langer|plus)\b(?!\s+(?:{TERRACE_WORDS}))",
]

# Speech-to-text glues words together ("thermo ashboard", "ipeboards"): allow a glued board suffix.
GLUED_BOARD_SUFFIX = r"(?:boards?|dielen?)?\b"


@cache
def branch_names() -> list[str]:
    return sorted({branch for article in load_articles() for branch in article["stock_branches"]})


def extract_filters(question: str) -> dict:
    """Filters found in the question. Keys: article_no, wood, category, min_length_mm, promotion, branch."""
    text = normalize(question)

    # Shortcut: only digit-written 7-digit numbers; a spoken "one three five ..." is not parsed.
    if article_number := re.search(r"\b\d{7}\b", text):
        return {"article_no": article_number.group()}  # an exact article makes other filters moot

    filters: dict = {}

    # Shortcut: one wood per question, the longest match wins ("thermo ash" before "ash").
    for spoken_wood in sorted(WOOD_GLOSSARY, key=len, reverse=True):
        if re.search(rf"\b{re.escape(spoken_wood)}{GLUED_BOARD_SUFFIX}", text):
            filters["wood"] = WOOD_GLOSSARY[spoken_wood]
            break

    # No leading \b, so "ashboard" still counts as a board. Both categories named = no restriction.
    named_categories = [category for category, words in CATEGORY_WORDS.items() if re.search(rf"(?:{words})\b", text)]
    if len(named_categories) == 1:
        filters["category"] = named_categories[0]

    for pattern in MIN_LENGTH_PATTERNS:
        if match := re.search(pattern, text):
            number, unit = match.groups()
            value = NUMBER_WORDS.get(number) or float(number.replace(",", "."))
            if unit.startswith(("mm", "milli")):
                mm_per_unit = 1
            elif unit.startswith(("cm", "zenti", "centi")):
                mm_per_unit = 10
            else:
                mm_per_unit = 1000
            filters["min_length_mm"] = int(value * mm_per_unit)
            break

    if re.search(rf"\b(?:{PROMOTION_WORDS})\b", text):
        filters["promotion"] = True

    # Shortcut: one branch per question, the first named in alphabetical order.
    for branch in branch_names():
        if re.search(rf"\b{re.escape(normalize(branch))}\b", text):
            filters["branch"] = branch
            break

    return filters


def article_matches(article: dict, filters: dict) -> bool:
    """True when the article satisfies every filter."""
    if "article_no" in filters and article["article_no"] != filters["article_no"]:
        return False
    # Thermo-ash is listed as species "Esche" with "Thermoesche" only in the name: check both.
    # Substring match on purpose: "ash" (Esche) also finds thermo-ash, "pine" (Kiefer) also thermo-pine.
    if "wood" in filters and normalize(filters["wood"]) not in normalize(article["name"] + " " + article["wood"]):
        return False
    if "category" in filters and article["category"] != filters["category"]:
        return False
    if "min_length_mm" in filters and (article["length_mm"] or 0) < filters["min_length_mm"]:
        return False
    if filters.get("promotion") and PROMOTION_LABEL not in article["labels"]:
        return False
    if "branch" in filters and filters["branch"] not in article["stock_branches"]:
        return False
    return True

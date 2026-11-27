"""Which language the customer speaks, so the answer comes back in the same language."""
import re

from text import normalize

# The shop's languages: Swiss national languages it serves, plus English.
LANGUAGE_NAMES = {"en": "English", "de": "German", "fr": "French", "it": "Italian"}

# Short words that are common in one language and rare in the others (accents removed by normalize)
COMMON_WORDS = {
    "de": {"ich", "habt", "ihr", "haben", "sie", "der", "die", "das", "und", "aus", "fur", "mit", "welche",
           "gibt", "es", "sind", "mir", "brauche", "eine", "einen", "ein", "auf", "lager", "wo"},
    "fr": {"je", "vous", "avez", "des", "les", "une", "pour", "est", "sont", "quelles", "quels", "planches",
           "bois", "cherche", "voudrais", "en", "du", "au"},
    "it": {"ho", "avete", "delle", "della", "per", "sono", "quali", "cerco", "vorrei", "il", "gli", "legno",
           "tavole", "di", "con"},
}


def detect_text_language(question: str) -> str:
    """Language code of a typed question: the language with most common words, English by default.

    Voice questions get their language from Whisper; typed ones have none, and without an explicit
    language the German shop data pulls the model's reply into German.
    Shortcut: a word count is enough for short shop questions; a real shop would use its page locale.
    """
    words = set(re.findall(r"[a-z]+", normalize(question)))
    hits = {language: len(words & common) for language, common in COMMON_WORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] >= 2 else "en"

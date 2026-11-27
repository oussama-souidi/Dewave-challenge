"""Text normalization shared by filter extraction and language detection."""
import unicodedata


def normalize(text: str) -> str:
    """Lowercase, remove accents and turn hyphens into spaces.

    'Lärche' -> 'larche', 'Ipé' -> 'ipe', 'thermo-ash' -> 'thermo ash'.
    Spoken and typed input, English and German, can then be matched with the same patterns.
    """
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return without_accents.replace("-", " ")

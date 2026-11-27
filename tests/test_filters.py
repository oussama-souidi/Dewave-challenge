"""Filter extraction is the hand-written logic most likely to break. Run: python -m pytest"""
import pytest

from filters import extract_filters

DECKING = "Terrassendielen Holz"
SUBSTRUCTURE = "Terrassen-Unterkonstruktionen"

CASES = [
    ("Which larch decking boards do you have, and in what lengths?", {"wood": "Lärche", "category": DECKING}),
    ("I need a thermo-ash board at least three metres long.",
     {"wood": "Thermoesche", "category": DECKING, "min_length_mm": 3000}),
    ("I need a thermo ash board at least 3 m long", {"wood": "Thermoesche", "category": DECKING, "min_length_mm": 3000}),
    ("Thermoesche Dielen mindestens 3,5 Meter", {"wood": "Thermoesche", "category": DECKING, "min_length_mm": 3500}),
    ("ipe boards 4 metres long", {"wood": "Ipé", "category": DECKING, "min_length_mm": 4000}),
    ("Are any ipe boards on promotion?", {"wood": "Ipé", "category": DECKING, "promotion": True}),
    ("Do you sell teak garden furniture?", {"wood": "Teak"}),
    ("What do you have for a terrace?", {}),
    # "4-metre terrace" is the project size, not a board length
    ("I'm building a 4-metre terrace. Which larch decking boards are in stock in Reiden?",
     {"wood": "Lärche", "category": DECKING, "branch": "Reiden"}),
    ("larch boards for a three metre long terrace", {"wood": "Lärche", "category": DECKING}),  # terrace, not board
    ("aluminium substructure for decking", {}),  # both categories named: no category filter
    ("Unterkonstruktion aus Lärche", {"wood": "Lärche", "category": SUBSTRUCTURE}),
    ("longer than 250 cm ash", {"wood": "Esche", "min_length_mm": 2500}),
    ("Tell me about article 1350152, is it larch?", {"article_no": "1350152"}),
    ("Qlick Light aluminium profiles for 140 mm boards", {}),
    # the shop's other languages
    ("Je cherche des planches en mélèze", {"wood": "Lärche", "category": DECKING}),
    ("Avete delle tavole di larice?", {"wood": "Lärche", "category": DECKING}),
    ("lambourdes en pin", {"wood": "Kiefer", "category": SUBSTRUCTURE}),
    # real faster-whisper transcripts of samples/*.wav: speech-to-text glues words together
    ("I need a thermo ashboard at least 3 meters long.",
     {"wood": "Thermoesche", "category": DECKING, "min_length_mm": 3000}),
    ("Are any ipeboards on promotion?", {"wood": "Ipé", "category": DECKING, "promotion": True}),
    ("Which Lärche decking boards do you have, and in what lengths?", {"wood": "Lärche", "category": DECKING}),
]


@pytest.mark.parametrize(("question", "expected_filters"), CASES)
def test_extract_filters(question, expected_filters):
    assert extract_filters(question) == expected_filters

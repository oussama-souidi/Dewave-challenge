"""Typed questions must be answered in the customer's language. Run: python -m pytest"""
import pytest

from language import detect_text_language


@pytest.mark.parametrize(("question", "language"), [
    ("Which larch decking boards do you have?", "en"),
    ("i want an ipé decking board", "en"),
    ("Habt ihr Terrassendielen aus Robinie?", "de"),
    ("Je cherche des planches en mélèze pour ma terrasse", "fr"),
    ("Avete delle tavole di larice per il giardino?", "it"),
])
def test_detect_text_language(question, language):
    assert detect_text_language(question) == language

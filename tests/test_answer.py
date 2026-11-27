"""The model's JSON must only reference products we sent it; facts and citations come from code.
Run: python -m pytest"""
import pytest

from answer import parse_answer, render_markdown, spoken_text
from catalog import Product


def product(name):
    return Product(name=name, category="", wood="", thickness_mm=None, width_mm=None, description="",
                   specs={}, variants=[], relevance=1.0)


PRODUCTS = [product("Ipe"), product("Larch")]


def test_valid_answer_keeps_items_in_order():
    answer = parse_answer({"type": "answer", "intro": "Here you go.", "items": [
        {"ref": 2, "title": "Larch board", "summary": "Local wood."},
        {"ref": 1, "title": "Ipé board", "summary": "Very hard."},
    ]}, PRODUCTS)
    assert answer.kind == "answer" and answer.intro == "Here you go."
    assert [item.product.name for item in answer.items] == ["Larch", "Ipe"]
    assert answer.invalid_refs == []


def test_made_up_and_duplicate_refs_are_dropped_and_reported():
    answer = parse_answer({"type": "answer", "intro": "x", "items": [
        {"ref": 1, "title": "a", "summary": ""}, {"ref": 7, "title": "b", "summary": ""},
        {"ref": 1, "title": "c", "summary": ""}, {"ref": "2", "title": "d", "summary": ""},
    ]}, PRODUCTS)
    assert [item.product.name for item in answer.items] == ["Ipe"]
    assert answer.invalid_refs == [7, 1, "2"]


def test_missing_title_falls_back_to_shop_name_and_unknown_type_to_answer():
    answer = parse_answer({"type": "something", "items": [{"ref": 2}]}, PRODUCTS)
    assert answer.kind == "answer"
    assert answer.items[0].title == "Larch"


def test_no_match_has_no_items():
    answer = parse_answer({"type": "no_match", "intro": "Sorry, no teak.", "items": []}, PRODUCTS)
    assert answer.kind == "no_match" and answer.items == []


def test_clarify_never_shows_products_even_if_the_model_lists_some():
    answer = parse_answer({"type": "clarify", "intro": "Boards or substructure?", "items": [{"ref": 1}]}, PRODUCTS)
    assert answer.items == [] and answer.invalid_refs == [1]


def test_malformed_replies_raise_value_error_or_are_skipped():
    with pytest.raises(ValueError):
        parse_answer(["not", "an", "object"], PRODUCTS)
    answer = parse_answer({"type": "answer", "intro": "x", "items": [2, {"ref": 1}]}, PRODUCTS)
    assert [item.product.name for item in answer.items] == ["Ipe"] and answer.invalid_refs == [2]


def test_rendered_answer_cites_link_and_article_number():
    from catalog import Variant
    larch = Product(name="Terrassendiele Lärche", category="", wood="Lärche", thickness_mm=25, width_mm=120,
                    description="", specs={}, relevance=1.0,
                    variants=[Variant("1330077", 4000, "https://shop/1330077", ["Reiden"], []),
                              Variant("1329851", 5000, "https://shop/1329851", [], ["Aktion"])])
    answer = parse_answer({"type": "answer", "intro": "We have larch.",
                           "items": [{"ref": 1, "title": "Larch board", "summary": "Local wood."}]}, [larch])
    text = render_markdown(answer, "en")
    assert "**[Larch board](https://shop/1330077)** [1]" in text
    assert "25 × 120 mm · lengths 4000–5000 mm · in stock at Reiden · **on promotion**" in text
    assert "[1] [Terrassendiele Lärche](https://shop/1330077) · Art-Nr 1330077 (+1 other lengths)" in text
    assert "Quellen" in render_markdown(answer, "de")


def test_rendered_answer_adds_board_plan_and_spoken_text_has_no_links():
    from catalog import Variant
    from project import TerraceSize
    larch = Product(name="Terrassendiele Lärche", category="Terrassendielen Holz", wood="Lärche", thickness_mm=25,
                    width_mm=120, description="", specs={}, relevance=1.0,
                    variants=[Variant("1330077", 4000, "https://shop/1330077", [], [])])
    answer = parse_answer({"type": "answer", "intro": "We have larch.",
                           "items": [{"ref": 1, "title": "Larch board", "summary": "Local wood."}]}, [larch])
    text = render_markdown(answer, "en", TerraceSize(4.0, 3.0))
    assert "For your 4 × 3 m terrace: 4000 mm boards, no offcut · 24 rows, about 26 boards" in text
    assert spoken_text(answer, "en") == "We have larch. Larch board. Local wood."

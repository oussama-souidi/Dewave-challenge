"""Terrace size parsing and the board plan. Run: python -m pytest"""
import pytest

from catalog import Product, Variant
from project import BoardPlan, TerraceSize, extract_terrace_size, plan_boards


@pytest.mark.parametrize(("question", "expected"), [
    ("I'm building a 4-metre terrace. Which larch boards do you have?", TerraceSize(4.0)),
    ("I'm building a 4 x 3 m terrace", TerraceSize(4.0, 3.0)),
    ("boards for a terrace of 3 m by 5 m", TerraceSize(5.0, 3.0)),  # boards run along the longer side
    ("Wir bauen eine Terrasse 4,5 x 3 Meter", TerraceSize(4.5, 3.0)),
    ("Je construis une terrasse de 6 m", TerraceSize(6.0)),
    ("a three metre long terrace", TerraceSize(3.0)),
    ("Which larch decking boards do you have?", None),
    ("I need a board at least 3 metres long", None),  # a board length, not a terrace
    ("21 x 145 mm boards", None),  # millimetres: a board profile
])
def test_extract_terrace_size(question, expected):
    assert extract_terrace_size(question) == expected


def decking(lengths, width_mm=120):
    return Product(name="Larch", category="Terrassendielen Holz", wood="Lärche", thickness_mm=25, width_mm=width_mm,
                   description="", specs={}, relevance=1.0,
                   variants=[Variant(str(length), length, f"https://shop/{length}", [], []) for length in lengths])


def test_length_that_fits_exactly_wins():
    plan = plan_boards(decking([3000, 4000, 5000]), TerraceSize(4.0))
    assert plan == BoardPlan(board_length_mm=4000, boards_per_row=1, offcut_mm=0)


def test_two_short_boards_beat_one_long_board_with_big_offcut():
    plan = plan_boards(decking([2450, 6100]), TerraceSize(4.9))
    assert (plan.board_length_mm, plan.boards_per_row, plan.offcut_mm) == (2450, 2, 0)


def test_rows_and_total_with_width():
    # 3000 mm / (120 + 7 mm gap) = 23.6 -> 24 rows; 24 boards + 5% = 25.2 -> 26
    plan = plan_boards(decking([4000]), TerraceSize(4.0, 3.0))
    assert (plan.rows, plan.total_boards) == (24, 26)


def test_substructures_get_no_board_plan():
    joist = decking([4000])
    joist.category = "Terrassen-Unterkonstruktionen"
    assert plan_boards(joist, TerraceSize(4.0, 3.0)) is None

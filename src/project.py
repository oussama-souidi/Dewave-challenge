"""Project help: turn "I'm building a 4 × 3 m terrace" into a board plan, with plain code (no LLM).

Customers know their project, not the article. This answers the brief's own example question.

Interface:
    extract_terrace_size("I'm building a 4 x 3 m terrace")  -> TerraceSize(length_m=4.0, width_m=3.0)
    plan_boards(product, terrace)                           -> BoardPlan (best length, rows, number of boards)

Assumptions, shown to the customer with the result: boards run along the terrace length, 7 mm gaps
(the shop sells 4 and 7 mm spacers), 5% extra for cutting.
"""
import math
import re
from dataclasses import dataclass

from catalog import Product
from filters import NUMBER, NUMBER_WORDS, TERRACE_WORDS
from text import normalize

DECKING_CATEGORY = "Terrassendielen Holz"
GAP_MM = 7
CUTTING_RESERVE = 0.05

METRES = r"(?:m|meters?|metres?)\b"  # metres only: "21 x 145 mm" is a board, not a terrace
TWO_SIDES = rf"{NUMBER}\s*(?:{METRES})?\s*(?:x|×|by|mal|per)\s*{NUMBER}\s*{METRES}"  # "4 x 3 m", "4 m by 3 m"
ONE_SIDE = [
    rf"{NUMBER}\s*{METRES}\s*(?:long\s+|lange?n?\s+)?(?:{TERRACE_WORDS})",  # "4-metre terrace", "4 Meter Terrasse"
    rf"(?:{TERRACE_WORDS})\s+(?:of\s+|von\s+|de\s+|di\s+)?{NUMBER}\s*{METRES}",  # "terrace of 4 m", "terrasse de 4 m"
]


@dataclass
class TerraceSize:
    length_m: float  # along the boards
    width_m: float | None = None  # across the boards; None when the customer gave one size only


@dataclass
class BoardPlan:
    board_length_mm: int
    boards_per_row: int  # boards end to end along the terrace length
    offcut_mm: int  # cut off per row
    rows: int | None = None  # rows of boards across the width (needs the width)
    total_boards: int | None = None  # rows × boards per row, plus the cutting reserve


def to_number(text: str) -> float:
    return NUMBER_WORDS.get(text) or float(text.replace(",", "."))


def extract_terrace_size(question: str) -> TerraceSize | None:
    text = normalize(question)
    if match := re.search(TWO_SIDES, text):
        first, second = sorted((to_number(match.group(1)), to_number(match.group(2))), reverse=True)
        return TerraceSize(length_m=first, width_m=second)  # boards along the longer side
    for pattern in ONE_SIDE:
        if match := re.search(pattern, text):
            return TerraceSize(length_m=to_number(match.group(1)))
    return None


def plan_boards(product: Product, terrace: TerraceSize) -> BoardPlan | None:
    """Best board length (smallest offcut per row, then fewest joints) and how many boards.
    None for products that are not decking boards or have no usable sizes."""
    if product.category != DECKING_CATEGORY or not product.width_mm or not product.lengths_mm:
        return None
    terrace_length_mm = round(terrace.length_m * 1000)

    def boards_and_offcut(board_length_mm: int) -> tuple[int, int]:
        boards_per_row = math.ceil(terrace_length_mm / board_length_mm)
        return boards_per_row, boards_per_row * board_length_mm - terrace_length_mm

    best_length = min(product.lengths_mm, key=lambda length: (boards_and_offcut(length)[1], boards_and_offcut(length)[0]))
    boards_per_row, offcut_mm = boards_and_offcut(best_length)
    plan = BoardPlan(board_length_mm=best_length, boards_per_row=boards_per_row, offcut_mm=offcut_mm)
    if terrace.width_m:
        plan.rows = math.ceil(terrace.width_m * 1000 / (product.width_mm + GAP_MM))
        plan.total_boards = math.ceil(plan.rows * boards_per_row * (1 + CUTTING_RESERVE))
    return plan

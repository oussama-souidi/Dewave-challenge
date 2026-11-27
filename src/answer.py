"""The one LLM call: write the customer's answer from the retrieved products.

Interface:
    generate_answer(question, search_result, language) -> Answer

    render_markdown(answer, language, terrace) -> the chat message: facts, board plan, accessories, sources

Division of work, so nothing factual can be invented:
- the model writes words: a one-sentence intro, and per product a short title and a one-sentence description;
- code drops any product reference that does not exist (parse_answer) and adds the facts (sizes, lengths,
  stock, promotion) and the citations (product link, shop name, article numbers) from the data (render_markdown).
"""
import json
import os
import time
from dataclasses import dataclass, field

import httpx

from catalog import Product, matching_substructure
from language import LANGUAGE_NAMES
from project import GAP_MM, TerraceSize, plan_boards
from retrieval import SearchResult

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"  # OpenAI-compatible
DEFAULT_MODEL = "gemini-flash-lite-latest"
ANSWER_KINDS = {"answer", "clarify", "no_match"}

# Specs that tell a customer what the product is like (per-length specs are excluded in catalog.py)
DESCRIPTIVE_SPECS = ("Oberfläche", "Kanten", "Montage", "Qualität", "Herkunft", "Dauerhaftigkeitsklasse",
                     "Dichte", "Marke", "Material", "Typ")

SYSTEM_PROMPT = """You are the product assistant of Woodpecker, a Swiss shop for wood and building materials.
You get the customer's QUESTION and up to 5 PRODUCTS from the catalogue (German shop data). Each product is
sold in one or more lengths. Use ONLY facts from PRODUCTS. Never invent products, properties, sizes or stock.

Return JSON:
{"type": "answer" | "clarify" | "no_match",
 "intro": "<one short sentence>",
 "items": [{"ref": <product ref>, "title": "<short product name>", "summary": "<one sentence>"}]}

answer   - intro answers the question directly in one sentence. If the question is about stock or promotion,
           answer that in the intro. items = only the products that really fit, most relevant first.
           title: short and customer-friendly, e.g. "Ipé decking board, smooth".
           summary: ONE sentence (max 25 words): what the product is and why a customer would choose it,
           from its specs and description (material, finish, edges, mounting, durability class, colour, origin).
           Do NOT mention sizes, lengths, stock or promotion in title or summary (not even "on promotion"):
           they are shown under each item automatically.
no_match - nothing in PRODUCTS fits the question, or PRODUCTS is empty. intro says so politely. items = [].
clarify  - the question is too broad to answer (only a project like "a terrace", no product type, wood or size).
           intro is ONE short question offering concrete options from FACETS. items = []."""


@dataclass
class AnswerItem:
    product: Product
    title: str  # customer-friendly product name, in the customer's language
    summary: str  # one sentence: what it is and why choose it


@dataclass
class Answer:
    kind: str  # "answer" | "clarify" | "no_match" | "error"
    intro: str
    items: list[AnswerItem] = field(default_factory=list)
    invalid_refs: list = field(default_factory=list)  # product refs the model made up; dropped
    token_usage: dict = field(default_factory=dict)
    model_reply: dict = field(default_factory=dict)  # the model's JSON as received; stored for the answer cache


def generate_answer(question: str, search_result: SearchResult, language: str) -> Answer:
    reply, token_usage = call_gemini(build_messages(question, search_result, language))
    answer = parse_answer(reply, search_result.products)
    answer.token_usage = token_usage
    answer.model_reply = reply
    return answer


def product_facts(ref: int, product: Product) -> dict:
    """What the model sees about one product. No URLs or article numbers: code adds those."""
    return {
        "ref": ref,
        "name": product.name,
        "category": product.category,
        "wood": product.wood,
        "thickness_mm": product.thickness_mm,
        "width_mm": product.width_mm,
        "lengths_mm": product.lengths_mm,
        "on_promotion": product.on_promotion,
        "branches_in_stock": product.branches_in_stock,
        "specs": {name: product.specs[name] for name in DESCRIPTIVE_SPECS if name in product.specs},
        "description": product.description[:400],
    }


def build_messages(question: str, search_result: SearchResult, language: str) -> list[dict]:
    products = "\n".join(json.dumps(product_facts(ref, product), ensure_ascii=False)
                         for ref, product in enumerate(search_result.products, start=1))
    language_name = LANGUAGE_NAMES.get(language, language)
    user_message = (
        f"QUESTION: {question}\n"
        f"FILTERS APPLIED: {json.dumps(search_result.filters, ensure_ascii=False)}\n"
        f"FACETS (all matching articles): {json.dumps(search_result.facets, ensure_ascii=False)}\n"
        f"PRODUCTS:\n{products or '(none)'}\n\n"
        # Last on purpose: otherwise the German data pulls the reply into German.
        f"Write intro, titles and summaries in {language_name}. Translate German shop words "
        f"(e.g. Terrassendiele = decking board, Unterkonstruktion = substructure)."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message}]


def call_gemini(messages: list[dict]) -> tuple[dict, dict]:
    """Returns (the model's JSON reply, token usage). Raises on missing key or HTTP errors."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (copy .env.example to .env)")
    request = {
        "model": os.getenv("GEMINI_MODEL") or DEFAULT_MODEL,
        "temperature": 0,
        "reasoning_effort": "minimal",  # least hidden "thinking" ("none" is rejected); latency matters here
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    # Retry only 429/503: the free tier rejected the request without generating anything, so the question
    # still gets exactly one generated answer.
    for attempt in range(3):
        response = httpx.post(GEMINI_URL, headers={"Authorization": f"Bearer {api_key}"}, json=request, timeout=20)
        if response.status_code not in (429, 503) or attempt == 2:
            break
        time.sleep(1 + attempt)
    response.raise_for_status()
    body = response.json()
    content = (body.get("choices") or [{}])[0].get("message", {}).get("content")
    if not content:  # e.g. the reply was blocked by a safety filter
        raise ValueError("the model returned no answer")
    # strict=False: the model sometimes puts raw line breaks inside JSON strings
    return json.loads(content, strict=False), body.get("usage", {})


def parse_answer(reply: dict, products: list[Product]) -> Answer:
    """Turn the model's JSON into an Answer, keeping only references to products we actually sent.
    Raises ValueError when the reply is not the JSON object we asked for."""
    if not isinstance(reply, dict):
        raise ValueError(f"expected a JSON object from the model, got {type(reply).__name__}")
    kind = reply.get("type") if reply.get("type") in ANSWER_KINDS else "answer"
    items, invalid_refs, used_refs = [], [], set()
    for item in reply.get("items") or []:
        if not isinstance(item, dict):  # e.g. a bare number instead of {"ref": ..., "title": ...}
            invalid_refs.append(item)
            continue
        ref = item.get("ref")
        if kind != "answer" or not isinstance(ref, int) or not 1 <= ref <= len(products) or ref in used_refs:
            invalid_refs.append(ref)  # clarify / no_match must not show products
            continue
        used_refs.add(ref)
        product = products[ref - 1]
        items.append(AnswerItem(product=product, title=item.get("title") or product.name,
                                summary=item.get("summary") or ""))
    return Answer(kind=kind, intro=reply.get("intro") or "", items=items, invalid_refs=invalid_refs)


# ---------------------------------------------------------------- rendering the answer for the customer
# Words added by code around the model's text, in the customer's language
TEXTS = {
    "en": {"sources": "Sources", "length": "length", "lengths": "lengths", "in_stock": "in stock at",
           "promotion": "on promotion", "clearance": "while stocks last", "other_lengths": "other lengths",
           "unavailable": "Sorry, the assistant is not available right now. Please try again in a moment.",
           "plan_for": "For your {size} terrace", "plan_boards": "{length} mm boards", "no_offcut": "no offcut",
           "offcut": "{mm} mm offcut per row", "per_row": "{n} per row",
           "plan_total": "{rows} rows, about {total} boards incl. 5% for cutting (7 mm gaps)",
           "also_needed": "Also needed for your terrace"},
    "de": {"sources": "Quellen", "length": "Länge", "lengths": "Längen", "in_stock": "an Lager in",
           "promotion": "in Aktion", "clearance": "solange Vorrat", "other_lengths": "weitere Längen",
           "unavailable": "Der Assistent ist gerade nicht erreichbar. Bitte versuchen Sie es gleich nochmals.",
           "plan_for": "Für Ihre Terrasse von {size}", "plan_boards": "Dielen à {length} mm",
           "no_offcut": "ohne Verschnitt", "offcut": "{mm} mm Verschnitt pro Reihe", "per_row": "{n} pro Reihe",
           "plan_total": "{rows} Reihen, ca. {total} Dielen inkl. 5% Verschnitt (7 mm Fugen)",
           "also_needed": "Dazu brauchen Sie"},
    "fr": {"sources": "Sources", "length": "longueur", "lengths": "longueurs", "in_stock": "en stock à",
           "promotion": "en promotion", "clearance": "jusqu'à épuisement du stock", "other_lengths": "autres longueurs",
           "unavailable": "L'assistant n'est pas disponible pour le moment. Veuillez réessayer dans un instant.",
           "plan_for": "Pour votre terrasse de {size}", "plan_boards": "lames de {length} mm",
           "no_offcut": "sans chute", "offcut": "{mm} mm de chute par rangée", "per_row": "{n} par rangée",
           "plan_total": "{rows} rangées, environ {total} lames, 5% de chute compris (joints de 7 mm)",
           "also_needed": "À prévoir aussi"},
    "it": {"sources": "Fonti", "length": "lunghezza", "lengths": "lunghezze", "in_stock": "disponibile a",
           "promotion": "in promozione", "clearance": "fino a esaurimento scorte", "other_lengths": "altre lunghezze",
           "unavailable": "L'assistente non è disponibile al momento. Riprovi tra poco.",
           "plan_for": "Per la sua terrazza di {size}", "plan_boards": "tavole da {length} mm",
           "no_offcut": "senza scarti", "offcut": "{mm} mm di scarto per fila", "per_row": "{n} per fila",
           "plan_total": "{rows} file, circa {total} tavole incl. 5% di scarto (fughe di 7 mm)",
           "also_needed": "Serve anche"},
}
MAX_ACCESSORIES_SHOWN = 2


def texts_for(language: str) -> dict:
    return TEXTS.get(language, TEXTS["en"])


def product_facts_line(product: Product, language: str) -> str:
    """'21 × 145 mm · lengths 2450–6100 mm · in stock at Reiden', straight from the data."""
    words = texts_for(language)
    facts = []
    if product.thickness_mm and product.width_mm:
        facts.append(f"{product.thickness_mm} × {product.width_mm} mm")
    lengths = product.lengths_mm
    if len(lengths) > 1:
        facts.append(f"{words['lengths']} {lengths[0]}–{lengths[-1]} mm")
    elif lengths:
        facts.append(f"{words['length']} {lengths[0]} mm")
    if product.branches_in_stock:
        facts.append(f"{words['in_stock']} {', '.join(product.branches_in_stock)}")
    if product.on_promotion:
        facts.append(f"**{words['promotion']}**")
    if product.while_stocks_last:
        facts.append(words["clearance"])
    return " · ".join(facts)


def article_numbers(product: Product, language: str) -> str:
    """'Art-Nr 1337479 (+12 other lengths)'. Article numbers are not consecutive, so no ranges."""
    numbers = [variant.article_no for variant in product.variants]
    if len(numbers) == 1:
        return f"Art-Nr {numbers[0]}"
    return f"Art-Nr {numbers[0]} (+{len(numbers) - 1} {texts_for(language)['other_lengths']})"


def markdown_link_text(text: str) -> str:
    """Shop data inside Markdown link syntax: drop the characters that would break the link."""
    return text.replace("[", "").replace("]", "").replace('"', "")


def metres(value: float) -> str:
    return f"{value:g}"  # 4.0 -> "4", 4.5 -> "4.5"


def board_plan_line(product: Product, terrace: TerraceSize, language: str) -> str:
    """'For your 4 × 3 m terrace: 4000 mm boards, no offcut · 24 rows, about 26 boards ...' ("" if not decking)."""
    plan = plan_boards(product, terrace)
    if not plan:
        return ""
    words = texts_for(language)
    size = f"{metres(terrace.length_m)} × {metres(terrace.width_m)} m" if terrace.width_m else f"{metres(terrace.length_m)} m"
    parts = [words["plan_boards"].format(length=plan.board_length_mm),
             words["no_offcut"] if plan.offcut_mm == 0 else words["offcut"].format(mm=plan.offcut_mm)]
    if plan.boards_per_row > 1:
        parts.append(words["per_row"].format(n=plan.boards_per_row))
    line = f"📐 {words['plan_for'].format(size=size)}: {', '.join(parts)}"
    if plan.total_boards:
        line += " · " + words["plan_total"].format(rows=plan.rows, total=plan.total_boards)
    return line


def complete_project_line(product: Product, language: str) -> str:
    """'Also needed: [larch substructure](url) · [spacers 7 mm](url)' for the top product ("" if nothing)."""
    links = []
    if substructure := matching_substructure(product):
        links.append(f"[{markdown_link_text(substructure.name)}]({substructure.url})")
    # spacers that match the gap the board plan assumes come first
    fitting_first = sorted(product.accessories, key=lambda accessory: f"{GAP_MM}mm" not in accessory["name"].replace(" ", ""))
    links += [f"[{markdown_link_text(accessory['name'])}]({accessory['url']})"
              for accessory in fitting_first[:MAX_ACCESSORIES_SHOWN]]
    return f"🧰 **{texts_for(language)['also_needed']}:** " + " · ".join(links) if links else ""


def render_markdown(answer: Answer, language: str, terrace: TerraceSize | None = None) -> str:
    """Intro, one short block per product (linked title, description, facts, board plan), what else the
    project needs, then the numbered sources."""
    if answer.kind == "error":
        return texts_for(language)["unavailable"]
    blocks = [answer.intro]
    for number, item in enumerate(answer.items, start=1):
        lines = [f"**[{markdown_link_text(item.title)}]({item.product.url})** [{number}]", item.summary,
                 product_facts_line(item.product, language)]
        if terrace:
            lines.append(board_plan_line(item.product, terrace, language))
        blocks.append("  \n".join(line for line in lines if line))
    if answer.items and (also_needed := complete_project_line(answer.items[0].product, language)):
        blocks.append(also_needed)
    if answer.items:
        sources = [f"[{number}] [{markdown_link_text(item.product.name)}]({item.product.url}) · "
                   f"{article_numbers(item.product, language)}"
                   for number, item in enumerate(answer.items, start=1)]
        blocks.append(f"**{texts_for(language)['sources']}**  \n" + "  \n".join(sources))
    return "\n\n".join(blocks)


def spoken_text(answer: Answer, language: str) -> str:
    """What the browser reads aloud: the intro, then name and description of each product.
    No sizes, links or sources: those are for reading, not listening."""
    if answer.kind == "error":
        return texts_for(language)["unavailable"]
    return " ".join([answer.intro] + [f"{item.title}. {item.summary}" for item in answer.items])

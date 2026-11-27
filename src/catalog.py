"""The scraped catalogue.

Two views of the same data:
- an *article* is one row of data/articles.jsonl: one article number, one length;
- a *product* groups the articles that differ only in length (same name and cross-section),
  e.g. "Terrassendiele Ipe 4-seitig glatt, 21 × 145 mm" sold in 10 lengths.
Retrieval and evaluation work on articles; answers and the UI talk about products.
"""
import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

ARTICLES_FILE = Path("data/articles.jsonl")

# Shop labels (German) and what they mean for a customer
PROMOTION_LABEL = "Aktion"
CLEARANCE_LABEL = "Solange Vorrat"  # "while stocks last"

# Specs that differ per length, so they don't describe the product as a whole
PER_LENGTH_SPECS = {"Länge", "Verpackung", "Nettogewicht"}


@cache
def load_articles() -> list[dict]:
    """All scraped articles, in file order (the vector index uses the same order)."""
    with ARTICLES_FILE.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


@dataclass
class Variant:
    """One length of a product = one article with its own article number and page."""
    article_no: str
    length_mm: int | None
    url: str
    stock_branches: list[str]
    labels: list[str]


@dataclass
class Product:
    name: str
    category: str
    wood: str
    thickness_mm: int | None
    width_mm: int | None
    description: str
    specs: dict[str, str]
    variants: list[Variant]  # sorted by length
    relevance: float  # best similarity score among its variants
    accessories: list[dict] = field(default_factory=list)  # shop's "Zubehör": {article_no, name, url}

    @property
    def url(self) -> str:
        """Page of the shortest variant; the shop lists the other lengths there under "Alternativen"."""
        return self.variants[0].url

    @property
    def lengths_mm(self) -> list[int]:
        return [variant.length_mm for variant in self.variants if variant.length_mm]

    @property
    def on_promotion(self) -> bool:
        return any(PROMOTION_LABEL in variant.labels for variant in self.variants)

    @property
    def while_stocks_last(self) -> bool:
        return any(CLEARANCE_LABEL in variant.labels for variant in self.variants)

    @property
    def branches_in_stock(self) -> list[str]:
        return sorted({branch for variant in self.variants for branch in variant.stock_branches})


def group_into_products(scored_articles: list[tuple[dict, float]]) -> list[Product]:
    """Group (article, similarity score) pairs into products, most relevant product first."""
    products: dict[tuple, Product] = {}
    for article, score in scored_articles:
        key = (article["name"], article["thickness_mm"], article["width_mm"])
        if key not in products:
            products[key] = Product(
                name=article["name"],
                category=article["category"],
                wood=article["wood"],
                thickness_mm=article["thickness_mm"],
                width_mm=article["width_mm"],
                description=article["description"],
                specs={name: value for name, value in article["specs"].items() if name not in PER_LENGTH_SPECS},
                variants=[],
                relevance=score,
            )
        product = products[key]
        product.relevance = max(product.relevance, score)
        known_accessories = {accessory["article_no"] for accessory in product.accessories}
        product.accessories += [accessory for accessory in article.get("accessories", [])
                                if accessory["article_no"] not in known_accessories]
        product.variants.append(Variant(
            article_no=article["article_no"],
            length_mm=article["length_mm"],
            url=article["url"],
            stock_branches=article["stock_branches"],
            labels=article["labels"],
        ))
    for product in products.values():
        product.variants.sort(key=lambda variant: variant.length_mm or 0)
    return sorted(products.values(), key=lambda product: product.relevance, reverse=True)


SUBSTRUCTURE_CATEGORY = "Terrassen-Unterkonstruktionen"


def matching_substructure(product: Product) -> Product | None:
    """For a decking board: a substructure from our catalogue in the same wood (larch boards -> larch joists).
    None for substructures themselves, boards without a species, or woods we have no substructure in."""
    if product.category == SUBSTRUCTURE_CATEGORY or not product.wood:
        return None
    same_wood = [(article, 1.0) for article in load_articles()
                 if article["category"] == SUBSTRUCTURE_CATEGORY and article["wood"] == product.wood]
    return group_into_products(same_wood)[0] if same_wood else None

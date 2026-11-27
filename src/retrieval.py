"""Find the articles that answer a question: structured filters first, then vector similarity.

Interface:
    search(question) -> SearchResult (filters used, top articles with scores, products for the answer)
    build_index()    -> embeds every article into data/index.npz (run once, see index.py)

At ~130 articles an exact numpy dot product is faster than any vector database and has nothing to
run; metadata stays in data/articles.jsonl, matched to the vectors by row order.
"""
import time
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from catalog import Product, group_into_products, load_articles
from filters import article_matches, extract_filters

INDEX_FILE = Path("data/index.npz")
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"  # multilingual: English questions, German data
TOP_ARTICLES = 10  # evaluated with recall@10 (eval.py)
MAX_PRODUCTS = 5  # products shown to the LLM and the customer


@dataclass
class SearchResult:
    filters: dict
    candidate_count: int  # articles left after the filters
    top_articles: list[tuple[dict, float]]  # (article, cosine similarity), best first
    products: list[Product]  # all candidates grouped by product, best first, at most MAX_PRODUCTS
    facets: dict  # how the candidates split by category and wood; helps the LLM ask a clarifying question


@cache
def embedding_model():
    from sentence_transformers import SentenceTransformer  # heavy import: load once, on first use
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def article_text_for_embedding(article: dict) -> str:
    """e5 models expect a "passage: " prefix for documents and "query: " for questions."""
    specs = ", ".join(f"{name}: {value}" for name, value in article["specs"].items())
    return (f"passage: {article['name']}. {article['category']} / {article['subcategory']}. "
            f"Holzart: {article['wood']}. Labels: {', '.join(article['labels'])}. {specs}. {article['description']}")


def build_index() -> None:
    started = time.perf_counter()
    articles = load_articles()
    vectors = embedding_model().encode([article_text_for_embedding(article) for article in articles],
                                       normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    np.savez(INDEX_FILE, vectors=vectors.astype(np.float32), article_no=[article["article_no"] for article in articles])
    print(f"indexed {len(articles)} articles, dim={vectors.shape[1]}, {time.perf_counter() - started:.1f}s")


@cache
def article_vectors() -> np.ndarray:
    """One normalized vector per article, same order as load_articles()."""
    index = np.load(INDEX_FILE)
    if list(index["article_no"]) != [article["article_no"] for article in load_articles()]:
        raise RuntimeError("data/index.npz is out of date with data/articles.jsonl: run python src/index.py")
    return index["vectors"]


def embed_question(text: str) -> np.ndarray:
    return embedding_model().encode(["query: " + text], normalize_embeddings=True)[0]


def search(question: str, use_filters: bool = True) -> SearchResult:
    """use_filters=False gives plain vector search; eval.py uses it to measure what the filters add."""
    filters = extract_filters(question) if use_filters else {}
    articles = load_articles()
    candidate_rows = [row for row, article in enumerate(articles) if article_matches(article, filters)]

    # Query expansion: add the German shop words so an English question lands near German data.
    search_text = " ".join([question, filters.get("wood", ""), filters.get("category", "")]).strip()
    if candidate_rows:
        scores = article_vectors()[candidate_rows] @ embed_question(search_text)  # cosine: vectors are normalized
    else:
        scores = np.array([])
    scored = sorted(((articles[row], round(float(score), 4)) for row, score in zip(candidate_rows, scores)),
                    key=lambda pair: pair[1], reverse=True)

    candidates = [article for article, _ in scored]
    return SearchResult(
        filters=filters,
        candidate_count=len(candidates),
        top_articles=scored[:TOP_ARTICLES],
        products=group_into_products(scored)[:MAX_PRODUCTS],
        facets={
            "category": dict(Counter(article["category"] for article in candidates)),
            "wood": dict(Counter(article["wood"] or "-" for article in candidates)),
        },
    )

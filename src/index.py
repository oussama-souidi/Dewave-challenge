"""Embed data/articles.jsonl into data/index.npz. Run once after scraping: python src/index.py"""
from retrieval import build_index



if __name__ == "__main__":
    build_index()

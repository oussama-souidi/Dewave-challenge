"""Every answered question is appended to logs/requests.jsonl, and the same file is the answer cache.

Interface:
    cache_key(question, language, products) -> str
    cached_reply(key) -> the model's JSON reply from an earlier identical request, or None
    log_request(entry)  -> appends one JSON line (question, filters, products, latency, tokens, reply...)

A cached reply is only reused when the normalized question, the language AND the products sent to the
model are the same, so a re-scrape that changes what we retrieve never reuses an outdated answer.
The reply holds only the model's words; facts (stock, lengths, links) are always rendered from current data.
"""
import json
import logging
import re
import threading
from functools import cache
from hashlib import sha1
from pathlib import Path

from catalog import Product
from text import normalize

LOG_FILE = Path("logs/requests.jsonl")
log = logging.getLogger("request_log")
_write_lock = threading.Lock()  # the web UI can answer two questions at the same time


def cache_key(question: str, language: str, products: list[Product]) -> str:
    """'Which LARCH boards do you have??' and 'which larch boards do you have' share a key."""
    words = " ".join(re.findall(r"[a-z0-9]+", normalize(question)))
    product_ids = ",".join(product.variants[0].article_no for product in products)
    return sha1(f"{language}|{words}|{product_ids}".encode()).hexdigest()


@cache
def _replies_by_key() -> dict[str, dict]:
    """Read the log once; later requests are added in memory by log_request."""
    replies: dict[str, dict] = {}
    if LOG_FILE.exists():
        for line in LOG_FILE.open(encoding="utf-8"):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:  # a half-written line must not break the app
                continue
            if entry.get("model_reply"):
                replies[entry["cache_key"]] = entry["model_reply"]
    return replies


def cached_reply(key: str) -> dict | None:
    return _replies_by_key().get(key)


def log_request(entry: dict) -> None:
    """Append one request. Never raises: losing a log line must not lose the customer's answer."""
    try:
        with _write_lock:
            LOG_FILE.parent.mkdir(exist_ok=True)
            with LOG_FILE.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if entry.get("model_reply"):
                _replies_by_key()[entry["cache_key"]] = entry["model_reply"]
    except OSError as error:
        log.warning("could not write request log: %s", error)

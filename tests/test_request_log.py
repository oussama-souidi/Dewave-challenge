"""The answer cache must only reuse a reply for the same question, language and products. Run: python -m pytest"""
import json

import request_log
from catalog import Product, Variant


def product(article_no):
    return Product(name="x", category="", wood="", thickness_mm=None, width_mm=None, description="", specs={},
                   relevance=1.0, variants=[Variant(article_no, 4000, "https://shop/x", [], [])])


def test_key_ignores_case_and_punctuation_but_not_products_or_language():
    larch = [product("1330077")]
    key = request_log.cache_key("Which LARCH boards do you have??", "en", larch)
    assert key == request_log.cache_key("which larch boards do you have", "en", larch)
    assert key != request_log.cache_key("which larch boards do you have", "de", larch)
    assert key != request_log.cache_key("which larch boards do you have", "en", [product("1168590")])


def test_logged_reply_is_found_again_and_survives_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(request_log, "LOG_FILE", tmp_path / "requests.jsonl")
    request_log._replies_by_key.cache_clear()
    reply = {"type": "answer", "intro": "We have larch.", "items": []}
    request_log.log_request({"cache_key": "abc", "question": "larch?", "model_reply": reply})
    request_log.log_request({"cache_key": "err", "question": "x", "model_reply": None})  # errors are not cached

    assert request_log.cached_reply("abc") == reply
    request_log._replies_by_key.cache_clear()  # simulate a restart: read the file again
    assert request_log.cached_reply("abc") == reply
    assert request_log.cached_reply("err") is None
    assert len((tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    request_log._replies_by_key.cache_clear()


def test_broken_log_line_is_skipped(tmp_path, monkeypatch):
    log_file = tmp_path / "requests.jsonl"
    log_file.write_text('{"cache_key": "a", "model_reply": {"type": "answer"}}\n{half a line', encoding="utf-8")
    monkeypatch.setattr(request_log, "LOG_FILE", log_file)
    request_log._replies_by_key.cache_clear()
    assert request_log.cached_reply("a") == {"type": "answer"}
    request_log._replies_by_key.cache_clear()
    assert json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])["cache_key"] == "a"

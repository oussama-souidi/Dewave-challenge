"""Collect decking articles from woodpeckershop.ch into data/articles.jsonl. Run: python src/scrape.py

Polite by construction: robots.txt is checked before every request, requests are rate-limited,
every page is cached on disk (a re-run makes no page requests) and a hard budget stops the run
before it exceeds MAX_REQUESTS.

Stock per branch is not shown on article pages to anonymous visitors, so it is read from the
category listing's public "Verfügbar ab <branch>" filter instead: one filtered listing per branch.
"""
import hashlib
import json
import math
import re
import time
from pathlib import Path
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

SHOP_URL = "https://www.woodpeckershop.ch"
USER_AGENT = "DewaveChallengePrototype/0.1 (interview task; 1 req/s; cached)"
CATEGORIES = {
    "Terrassendielen Holz": "/de/catalog/terrassendielen-holz-bgNErLRjdm15nAQV3DqA04NK",
    "Terrassen-Unterkonstruktionen": "/de/catalog/terrassen-unterkonstruktionen-k4QnRAyjLoQGGmrzdD15vYAP",
}
ITEMS_PER_LISTING_PAGE = 12  # shop default; a larger page size is a session preference, not a URL parameter
MAX_REQUESTS = 200  # budget from the brief
SECONDS_BETWEEN_REQUESTS = 1.0
CACHE_DIR = Path("cache")
OUTPUT_FILE = Path("data/articles.jsonl")

http_client = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)
robots_rules = RobotFileParser()
requests_made = 0


def fetch_page(path: str) -> str:
    """HTML of a shop page, from the disk cache when possible."""
    global requests_made
    url = SHOP_URL + path
    cache_file = CACHE_DIR / (hashlib.sha1(url.encode()).hexdigest() + ".html")
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    if not robots_rules.can_fetch(USER_AGENT, url):
        raise PermissionError(f"robots.txt disallows {url}")
    if requests_made >= MAX_REQUESTS:
        raise RuntimeError(f"request budget of {MAX_REQUESTS} exhausted")
    time.sleep(SECONDS_BETWEEN_REQUESTS)
    requests_made += 1
    response = http_client.get(url)
    response.raise_for_status()
    cache_file.write_text(response.text, encoding="utf-8")
    return response.text


def clean_text(element) -> str:
    """Visible text of an HTML element with whitespace collapsed; "" when the element is missing."""
    return " ".join(element.get_text(" ").split()) if element else ""


def parse_millimetres(value: str | None) -> int | None:
    """'5000 mm' -> 5000. Anything else (missing, '---') -> None: missing values stay empty, never guessed."""
    match = re.fullmatch(r"(\d+)\s*mm", value or "")
    return int(match.group(1)) if match else None


def listing_item_paths(listing_path: str) -> tuple[list[str], BeautifulSoup]:
    """Article page paths of a (possibly filtered) category listing, across all its pages.
    Also returns the first page, which holds the branch filter."""
    first_page = BeautifulSoup(fetch_page(listing_path), "lxml")
    result_count = first_page.select_one(".itemlist__meta-found span")
    page_count = math.ceil(int(clean_text(result_count)) / ITEMS_PER_LISTING_PAGE) if result_count else 1
    separator = "&" if "?" in listing_path else "?"
    item_paths: list[str] = []
    for page_number in range(1, page_count + 1):
        page = first_page if page_number == 1 else BeautifulSoup(
            fetch_page(f"{listing_path}{separator}page={page_number}"), "lxml")
        for link in page.select('a[href^="/de/item/"]'):
            item_path = link["href"].split("#")[0]
            if item_path not in item_paths:
                item_paths.append(item_path)
    return item_paths, first_page


def parse_article_page(html: str, path: str, category: str, stock_branches: list[str]) -> dict:
    page = BeautifulSoup(html, "lxml")
    specs = {
        clean_text(row.th): clean_text(row.td)
        for table in page.select("table.itemdetails__datatable")
        for row in table.select("tr")
        if row.th and row.td
    }
    description, accessories = "", []
    for section in page.select(".itemdetails__section"):
        heading = clean_text(section.select_one(".itemdetails__heading"))
        if heading == "Beschreibung":
            description = clean_text(section).removeprefix("Beschreibung").strip()
        elif heading == "Zubehör":  # accessories the shop recommends with this article (spacers, clips...)
            for item in section.select(".shopitem"):
                title = item.select_one("a.shopitem__title")
                number = item.select_one(".shopitem__id td:last-child")
                if title and number:
                    accessories.append({"article_no": clean_text(number), "name": clean_text(title),
                                        "url": SHOP_URL + title["href"]})
    breadcrumbs = [clean_text(item) for item in page.select("ul.breadcrumbs li")]
    return {
        "article_no": clean_text(page.select_one(".item__matchcodes td")),
        "name": clean_text(page.select_one("h1.item__title")),
        "url": SHOP_URL + path,
        "category": category,
        "subcategory": breadcrumbs[-1] if breadcrumbs else "",
        "wood": specs.get("Holzart", ""),
        "length_mm": parse_millimetres(specs.get("Länge")),
        "width_mm": parse_millimetres(specs.get("Breite")),
        "thickness_mm": parse_millimetres(specs.get("Stärke")),
        "labels": [flag["title"] for flag in page.select(".item__flags .flag[title]")],
        "stock_branches": stock_branches,
        "specs": specs,
        "description": description,
        "accessories": accessories,
    }


def main() -> None:
    global requests_made
    CACHE_DIR.mkdir(exist_ok=True)
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    started = time.perf_counter()
    # Fetched with our own client, so robots.txt also sees our honest User-Agent
    robots_response = http_client.get(SHOP_URL + "/robots.txt")
    robots_response.raise_for_status()
    robots_rules.parse(robots_response.text.splitlines())
    requests_made += 1

    articles_by_number: dict[str, dict] = {}
    for category, listing_path in CATEGORIES.items():
        item_paths, first_page = listing_item_paths(listing_path)

        # The listing's "Verfügbar ab" filter: checkbox value = branch id, next <span> = branch name
        branches = {
            checkbox["value"]: clean_text(checkbox.find_next_sibling("span"))
            for checkbox in first_page.select('input[name="available_wh"]')
        }
        branches_with_stock: dict[str, list[str]] = {}  # item path -> branches that have it
        for branch_id, branch_name in branches.items():
            for item_path in listing_item_paths(f"{listing_path}?available_wh={branch_id}")[0]:
                branches_with_stock.setdefault(item_path, []).append(branch_name)

        for item_path in item_paths:
            article = parse_article_page(fetch_page(item_path), item_path, category,
                                         sorted(branches_with_stock.get(item_path, [])))
            articles_by_number.setdefault(article["article_no"], article)
        print(f"{category}: {len(item_paths)} articles, branches={list(branches.values())}")

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for article in articles_by_number.values():
            file.write(json.dumps(article, ensure_ascii=False) + "\n")
    print(f"wrote {len(articles_by_number)} articles to {OUTPUT_FILE} | "
          f"network requests: {requests_made} | {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()

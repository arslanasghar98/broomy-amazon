"""
Amazon product scraper using requests + BeautifulSoup.
Same data extraction logic as the reference repo's playwright_utils.py
but without browser automation.
"""

import logging
import re
import sys
import time
import random
from typing import Optional
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def _print_api(msg: str) -> None:
    print(f"\033[94m    ↗ API  |  {msg}\033[0m")
    sys.stdout.flush()

def _print_result(msg: str) -> None:
    print(f"\033[92m    ✔ RESULT  |  {msg}\033[0m")
    sys.stdout.flush()

def _print_error(msg: str) -> None:
    print(f"\033[91m    ✖ ERROR  |  {msg}\033[0m")
    sys.stdout.flush()

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;"
        "q=0.9,image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}


def extract_search_terms(natural_query: str) -> str:
    """Extract clean search terms from natural language (same as ref repo)."""
    query = natural_query.lower().strip()

    stop_patterns = [
        r"\bi\s+(want|need|am\s+looking\s+for|would\s+like)\s+",
        r"\bsome\s+",
        r"\ba\s+",
        r"\ban\s+",
        r"\bnew\s+",
        r"\bgood\s+",
        r"\bnice\s+",
        r"\bquality\s+",
        r"\blooking\s+for\s+",
        r"\bshopping\s+for\s+",
        r"\bfind\s+me\s+",
        r"\bget\s+me\s+",
        r"\bbuy\s+me\s+",
        r"\bpurchase\s+",
    ]

    for pattern in stop_patterns:
        query = re.sub(pattern, "", query)

    query = re.sub(r"\s+", " ", query).strip()
    return query if query else natural_query.strip()


def _extract_product(element) -> Optional[dict]:
    """Extract data from a single search result element (mirrors ref repo logic)."""
    product = {
        "title": None,
        "price": None,
        "rating": None,
        "num_reviews": None,
        "image_url": None,
        "product_url": None,
        "asin": None,
        "is_prime": False,
        "is_sponsored": False,
    }

    asin = element.get("data-asin", "").strip()
    if asin and len(asin) == 10:
        product["asin"] = asin

    title_el = element.select_one("h2 a span, h2 span")
    if title_el:
        product["title"] = title_el.get_text(strip=True)

    price_el = element.select_one("span.a-price .a-offscreen")
    if price_el:
        product["price"] = price_el.get_text(strip=True)
    else:
        price_whole = element.select_one("span.a-price-whole")
        price_frac = element.select_one("span.a-price-fraction")
        if price_whole:
            whole = price_whole.get_text(strip=True).rstrip(".")
            frac = price_frac.get_text(strip=True) if price_frac else "00"
            product["price"] = f"${whole}.{frac}"

    rating_el = element.select_one("span.a-icon-alt")
    if rating_el:
        rating_text = rating_el.get_text(strip=True)
        match = re.match(r"([\d.]+)\s+out\s+of\s+5", rating_text)
        if match:
            product["rating"] = float(match.group(1))

    reviews_el = element.select_one("span.a-size-base.s-underline-text")
    if reviews_el:
        reviews_text = reviews_el.get_text(strip=True).replace(",", "")
        if reviews_text.isdigit():
            product["num_reviews"] = int(reviews_text)

    img_el = element.select_one("img.s-image")
    if img_el:
        product["image_url"] = img_el.get("src")

    link_el = element.select_one("h2 a")
    if link_el:
        href = link_el.get("href", "")
        if href:
            product["product_url"] = (
                f"https://www.amazon.com{href}" if href.startswith("/") else href
            )
            if not product["asin"]:
                m = re.search(r"/dp/([A-Z0-9]{10})", href)
                if m:
                    product["asin"] = m.group(1)

    if element.select_one("i.a-icon-prime"):
        product["is_prime"] = True

    sponsored_el = element.select_one(".s-label-popover-hover, .puis-label-popover-default")
    if sponsored_el and "sponsor" in sponsored_el.get_text(strip=True).lower():
        product["is_sponsored"] = True

    if product["title"] and product["asin"]:
        return product
    return None


def search_amazon(query: str, max_results: int = 5) -> dict:
    """
    Scrape Amazon search results. Returns structured data with real ASINs.
    """
    search_terms = extract_search_terms(query)
    encoded = quote_plus(search_terms)
    url = f"https://www.amazon.com/s?k={encoded}"
    try:
        delay = random.uniform(0.5, 1.5)
        _print_api(f"GET {url}  (delay {delay:.1f}s)")
        time.sleep(delay)

        resp = requests.get(url, headers=HEADERS, timeout=15)
        _print_result(f"Amazon search HTTP {resp.status_code}  |  {len(resp.content)} bytes")
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        elements = soup.select('[data-component-type="s-search-result"]')
        if not elements:
            elements = soup.select("div[data-asin]")
            elements = [e for e in elements if e.get("data-asin", "").strip()]

        products = []
        skipped_sponsored = 0
        for el in elements:
            if len(products) >= max_results:
                break
            p = _extract_product(el)
            if p and not p["is_sponsored"]:
                products.append(p)
            elif p and p["is_sponsored"]:
                skipped_sponsored += 1

        _print_result(f"Parsed {len(products)} products (skipped {skipped_sponsored} sponsored)")

        return {
            "success": True,
            "query": query,
            "search_terms": search_terms,
            "results": products,
            "total_found": len(products),
            "search_url": url,
        }

    except Exception as e:
        _print_error(f"Amazon search FAILED: {e}")
        return {
            "success": False,
            "query": query,
            "search_terms": search_terms,
            "error": str(e),
            "results": [],
            "search_url": url,
        }


def get_product_page(asin: str) -> dict:
    """Scrape a single product page by ASIN for detailed info."""
    url = f"https://www.amazon.com/dp/{asin}"
    try:
        delay = random.uniform(0.5, 1.5)
        _print_api(f"GET {url}  (delay {delay:.1f}s)")
        time.sleep(delay)

        resp = requests.get(url, headers=HEADERS, timeout=15)
        _print_result(f"Product page HTTP {resp.status_code}  |  {len(resp.content)} bytes")
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        info = {"asin": asin, "url": url}

        title_el = soup.select_one("#productTitle")
        if title_el:
            info["title"] = title_el.get_text(strip=True)

        price_el = soup.select_one(
            "#priceblock_ourprice, #priceblock_dealprice, "
            "span.a-price .a-offscreen, .a-price-whole"
        )
        if price_el:
            info["price"] = price_el.get_text(strip=True)

        rating_el = soup.select_one("#acrPopover .a-icon-alt")
        if rating_el:
            text = rating_el.get_text(strip=True)
            m = re.match(r"([\d.]+)", text)
            if m:
                info["rating"] = float(m.group(1))

        reviews_el = soup.select_one("#acrCustomerReviewText")
        if reviews_el:
            text = reviews_el.get_text(strip=True).replace(",", "")
            m = re.match(r"(\d+)", text)
            if m:
                info["num_reviews"] = int(m.group(1))

        feature_els = soup.select("#feature-bullets li span.a-list-item")
        if feature_els:
            info["features"] = [f.get_text(strip=True) for f in feature_els[:6]]

        avail_el = soup.select_one("#availability span")
        if avail_el:
            info["stock_status"] = avail_el.get_text(strip=True)

        _print_result(f"Parsed: ASIN={asin}  title={info.get('title', '?')[:50]!r}  price={info.get('price')}")
        return {"success": True, **info}

    except Exception as e:
        _print_error(f"Product page FAILED for ASIN={asin}: {e}")
        return {"success": False, "asin": asin, "url": url, "error": str(e)}

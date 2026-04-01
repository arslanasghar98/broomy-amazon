"""
Product search tools for Amazon shopping agent using LangGraph.
Scrapes real Amazon search results — returns actual products with ASINs.
"""

import logging
import sys

from langchain_core.tools import tool
from tools.amazon_scraper import search_amazon, get_product_page

logger = logging.getLogger(__name__)


def _print_tool(msg: str) -> None:
    print(f"\033[95m  ▶ TOOL  |  {msg}\033[0m")
    sys.stdout.flush()

def _print_result(msg: str) -> None:
    print(f"\033[92m    ✔ RESULT  |  {msg}\033[0m")
    sys.stdout.flush()


@tool
def search_amazon_products(query: str, max_results: int = 5) -> str:
    """Search Amazon for products using natural language.
    Returns real products with ASIN, title, price, rating, and links.

    Args:
        query: Natural language search query (e.g., "I want new spoons", "wireless mouse")
        max_results: Maximum number of results to return (default: 5)

    Returns:
        String with formatted search results including ASINs and prices.
    """
    _print_tool(f"search_amazon_products  |  query={query!r}  max_results={max_results}")
    data = search_amazon(query, max_results)

    if not data["success"]:
        logger.warning("[TOOL] Amazon search failed: %s", data.get("error", "Unknown"))
        return f"Search failed: {data.get('error', 'Unknown error')}\n\nYou can try manually: {data['search_url']}"

    if not data["results"]:
        _print_result("search_amazon_products → 0 results")
        return f"No products found for '{query}'.\n\nTry browsing: {data['search_url']}"

    _print_result(f"search_amazon_products → {data['total_found']} products (terms={data['search_terms']!r})")
    lines = []
    lines.append(f"Found {data['total_found']} products for '{data['search_terms']}':\n")

    for i, p in enumerate(data["results"], 1):
        lines.append(f"**{i}. {p['title'][:100]}**")
        lines.append(f"   ASIN: {p['asin']}")
        if p["price"]:
            lines.append(f"   Price: {p['price']}")
        if p["rating"]:
            rating_str = f"   Rating: {p['rating']}/5"
            if p["num_reviews"]:
                rating_str += f" ({p['num_reviews']:,} reviews)"
            lines.append(rating_str)
        if p["is_prime"]:
            lines.append("   Prime eligible")
        lines.append(f"   Link: https://www.amazon.com/dp/{p['asin']}")
        lines.append("")

    result = "\n".join(lines)
    return result


@tool
def get_product_details(query: str, product_index: int = 1) -> str:
    """Get detailed information about a specific product from search results.
    Searches Amazon, picks the product at the given index, and scrapes its detail page.

    Args:
        query: Search query to find the product
        product_index: Which product to get details for (1-based index)

    Returns:
        String with detailed product information.
    """
    _print_tool(f"get_product_details  |  query={query!r}  index={product_index}")
    data = search_amazon(query, max_results=10)

    if not data["success"] or not data["results"]:
        return f"Could not find products for '{query}'."

    if product_index < 1 or product_index > len(data["results"]):
        return f"Invalid product index. Choose between 1 and {len(data['results'])}."

    product = data["results"][product_index - 1]
    asin = product["asin"]
    print(f"\033[95m    Fetching detail page for ASIN={asin}\033[0m")
    sys.stdout.flush()

    details = get_product_page(asin)

    lines = []
    title = details.get("title", product["title"])
    lines.append(f"**{title}**")
    lines.append(f"ASIN: {asin}")

    price = details.get("price", product.get("price"))
    if price:
        lines.append(f"Price: {price}")

    if details.get("rating"):
        rating_str = f"Rating: {details['rating']}/5"
        if details.get("num_reviews"):
            rating_str += f" ({details['num_reviews']:,} reviews)"
        lines.append(rating_str)

    if details.get("stock_status"):
        lines.append(f"Stock: {details['stock_status']}")

    if details.get("features"):
        lines.append("\nKey Features:")
        for f in details["features"]:
            lines.append(f"  - {f}")

    lines.append(f"\nProduct page: https://www.amazon.com/dp/{asin}")

    result = "\n".join(lines)
    _print_result(f"get_product_details → ASIN={asin}  title={title[:50]!r}")
    return result


@tool
def add_product_to_cart(query: str, product_index: int = 1, quantity: int = 1) -> str:
    """Search Amazon, pick the product at the given index, and provide a direct link to add it to cart.

    Args:
        query: Search query to find the product
        product_index: Which product to add (1-based index from search results)
        quantity: How many to add to cart (default: 1)

    Returns:
        String with product info and a clickable link to the product page.
    """
    _print_tool(f"add_product_to_cart  |  query={query!r}  index={product_index}  qty={quantity}")
    data = search_amazon(query, max_results=10)

    if not data["success"] or not data["results"]:
        return f"Could not find products for '{query}'."

    if product_index < 1 or product_index > len(data["results"]):
        return f"Invalid product index. Choose between 1 and {len(data['results'])}."

    product = data["results"][product_index - 1]
    asin = product["asin"]
    title = product["title"][:80]
    price = product.get("price", "N/A")
    _print_result(f"add_product_to_cart → ASIN={asin}  price={price}")

    cart_url = f"https://www.amazon.com/gp/aws/cart/add.html?ASIN.1={asin}&Quantity.1={quantity}"
    product_url = f"https://www.amazon.com/dp/{asin}"

    return (
        f"**{title}**\n"
        f"ASIN: {asin} | Price: {price}\n\n"
        f"[Click here to Add to Cart]({cart_url})\n\n"
        f"If that doesn't work, open the [product page]({product_url}) and click Add to Cart manually."
    )


PRODUCT_SEARCH_TOOLS = [
    search_amazon_products,
    get_product_details,
    add_product_to_cart,
]

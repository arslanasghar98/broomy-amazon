"""
Cart management tools for Amazon shopping agent.
Uses Amazon Add-to-Cart URL (works without AssociateTag) + direct product page fallback.
"""

import logging
import re
import sys
from langchain_core.tools import tool

logger = logging.getLogger(__name__)


def _print_tool(msg: str) -> None:
    print(f"\033[95m  ▶ TOOL  |  {msg}\033[0m")
    sys.stdout.flush()

def _print_result(msg: str) -> None:
    print(f"\033[92m    ✔ RESULT  |  {msg}\033[0m")
    sys.stdout.flush()

_session_cart: list[dict] = []


def get_session_cart() -> list[dict]:
    return _session_cart


def clear_session_cart():
    _session_cart.clear()


def _build_add_to_cart_url(items: list[dict]) -> str:
    """Build Amazon Add-to-Cart URL for one or more items."""
    base = "https://www.amazon.com/gp/aws/cart/add.html"
    params = []
    for i, item in enumerate(items, 1):
        params.append(f"ASIN.{i}={item['asin']}")
        params.append(f"Quantity.{i}={item.get('quantity', 1)}")
    return f"{base}?{'&'.join(params)}"


@tool
def add_to_cart_by_url(product_url: str, quantity: int = 1) -> str:
    """Add a product to cart. Provides both a one-click Add-to-Cart link and a direct product page link.

    Args:
        product_url: Direct Amazon product URL or ASIN (e.g., "B07PGL2ZSL" or full URL)
        quantity: How many to add (default: 1)

    Returns:
        String with clickable Add-to-Cart link and product page fallback.
    """
    _print_tool(f"add_to_cart_by_url  |  url/asin={product_url[:60]!r}  qty={quantity}")
    asin = product_url.strip()
    if "amazon.com" in asin:
        match = re.search(r"/(?:dp|gp/product)/([A-Z0-9]{10})", asin)
        if match:
            asin = match.group(1)
        else:
            return f"Could not extract ASIN from URL: {product_url}"

    cart_url = _build_add_to_cart_url([{"asin": asin, "quantity": quantity}])
    product_url = f"https://www.amazon.com/dp/{asin}"

    _session_cart.append({"asin": asin, "quantity": quantity})
    _print_result(f"Added ASIN={asin} qty={quantity} → cart has {len(_session_cart)} items")

    return (
        f"**Add {quantity}x to cart:**\n"
        f"[Click here to Add to Cart]({cart_url})\n\n"
        f"If that doesn't work, open the [product page]({product_url}) and click Add to Cart manually."
    )


@tool
def view_cart() -> str:
    """View items that have been queued this session.

    Returns:
        String with current session cart contents and a combined Add-to-Cart link.
    """
    _print_tool(f"view_cart  |  {len(_session_cart)} items in cart")
    if not _session_cart:
        return "Your session cart is empty. Search for products and add them!"

    lines = [f"Session Cart ({len(_session_cart)} items):"]
    lines.append("-" * 40)

    for i, item in enumerate(_session_cart, 1):
        asin = item["asin"]
        qty = item["quantity"]
        url = f"https://www.amazon.com/dp/{asin}"
        lines.append(f"{i}. [{asin}]({url}) | Qty: {qty}")

    total_qty = sum(i["quantity"] for i in _session_cart)
    lines.append(f"\nTotal items: {total_qty}")

    combined_url = _build_add_to_cart_url(_session_cart)
    lines.append(f"\n[Add all items to cart at once]({combined_url})")

    return "\n".join(lines)


CART_TOOLS = [
    add_to_cart_by_url,
    view_cart,
]

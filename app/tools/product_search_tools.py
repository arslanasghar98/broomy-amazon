"""
Product search tools for Amazon shopping agent using LangGraph.
Scrapes real Amazon search results — returns actual products with ASINs.
"""

from langchain_core.tools import tool
from tools.amazon_scraper import search_amazon, get_product_page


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
    data = search_amazon(query, max_results)

    if not data["success"]:
        return f"Search failed: {data.get('error', 'Unknown error')}\n\nYou can try manually: {data['search_url']}"

    if not data["results"]:
        return f"No products found for '{query}'.\n\nTry browsing: {data['search_url']}"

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

    return "\n".join(lines)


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
    data = search_amazon(query, max_results=10)

    if not data["success"] or not data["results"]:
        return f"Could not find products for '{query}'."

    if product_index < 1 or product_index > len(data["results"]):
        return f"Invalid product index. Choose between 1 and {len(data['results'])}."

    product = data["results"][product_index - 1]
    asin = product["asin"]

    # Get detailed page info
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

    return "\n".join(lines)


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
    data = search_amazon(query, max_results=10)

    if not data["success"] or not data["results"]:
        return f"Could not find products for '{query}'."

    if product_index < 1 or product_index > len(data["results"]):
        return f"Invalid product index. Choose between 1 and {len(data['results'])}."

    product = data["results"][product_index - 1]
    asin = product["asin"]
    title = product["title"][:80]
    price = product.get("price", "N/A")

    cart_url = f"https://www.amazon.com/gp/aws/cart/add.html?ASIN.1={asin}&Quantity.1={quantity}"
    product_url = f"https://www.amazon.com/dp/{asin}"

    return (
        f"**{title}**\n"
        f"ASIN: {asin} | Price: {price}\n\n"
        f"[Click here to Add to Cart]({cart_url})\n\n"
        f"If that doesn't work, open the [product page]({product_url}) and click Add to Cart manually."
    )


# List of all product search tools for the agent
PRODUCT_SEARCH_TOOLS = [
    search_amazon_products,
    get_product_details,
    add_product_to_cart,
]

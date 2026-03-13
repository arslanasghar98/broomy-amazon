# Building a conversational AI Amazon shopping agent in Python

**The most viable architecture combines an LLM with tool use (Claude or OpenAI) for natural language understanding, the Amazon Product Advertising API for product search, and Amazon's official Add-to-Cart URL scheme for cart operations.** There is no official Amazon API that programmatically manages a buyer's cart server-side — the old PA API 4.0 cart endpoints (CartCreate, CartAdd) were removed in PA API 5.0 and never replaced. Your agent searches products via API, then generates a clickable Amazon URL that adds items to the user's cart in their browser. This guide covers every layer of this architecture with production-ready Python code.

---

## Amazon killed its Cart API — here's what actually works

Amazon's Product Advertising API underwent a major breaking change between versions 4.0 and 5.0. The older API included `CartCreate`, `CartAdd`, `CartModify`, `CartGet`, and `CartClear` operations that created and managed remote shopping carts. **PA API 5.0 removed all cart operations entirely.** Amazon's official FAQ states plainly: *"Cart API support is removed with PA API 5. You can use Add to Cart form."*

PA API 5.0 now offers only four operations: `SearchItems`, `GetItems`, `GetVariations`, and `GetBrowseNodes` — all read-only product data retrieval. Critically, **PA API 5.0 itself is being deprecated on April 30, 2026**, replaced by the new Amazon Creators API, which uses OAuth 2.0 authentication but offers the same operations with no cart endpoints.

Here's the landscape of every Amazon API evaluated for cart management:

| API | Cart Support | Actual Purpose |
|-----|-------------|----------------|
| PA API 5.0 / Creators API | ❌ None | Product data retrieval for affiliates |
| Selling Partner API (SP-API) | ❌ None | Seller operations (orders, inventory) |
| Amazon Pay API | ❌ None | Payment processing on merchant sites |
| Amazon Advertising API | ❌ None | Sponsored product campaigns |
| Add-to-Cart URL | ✅ **Yes** | Browser redirect that adds items to cart |

The **Add-to-Cart URL** is the only Amazon-sanctioned mechanism for adding products to a user's cart. It works via a simple GET request that opens in the user's browser:

```
https://www.amazon.com/gp/aws/cart/add.html?AssociateTag=yourtag-20&ASIN.1=B07PGL2ZSL&Quantity.1=1
```

The URL parameters follow a numbered pattern — `ASIN.1`, `Quantity.1`, `ASIN.2`, `Quantity.2` — supporting multiple items in a single link. The `AssociateTag` is optional but required for affiliate commission tracking. When the user clicks this URL, Amazon adds the items to whichever account is logged in to their browser. No server-side authentication is needed from the developer.

Browser automation via Selenium or Playwright can technically interact with Amazon's website to add items to cart and even complete checkout. However, Amazon's Conditions of Use explicitly prohibit *"the use of any robot, spider, scraper, or other automated means to access Amazon Services."* Amazon deploys aggressive bot detection including CAPTCHAs, browser fingerprinting, `navigator.webdriver` checks, and IP rate limiting. Accounts used with automation risk permanent banning.

---

## The agent loop: how Claude turns "add tissues to my cart" into API calls

The core pattern for a conversational shopping agent uses the LLM as a reasoning engine that decides when and how to call external tools. Both Anthropic's Claude and OpenAI's GPT models support tool use (function calling), where you define available functions with JSON Schema, and the model outputs structured tool calls when appropriate.

Here is a complete, production-ready agent class using **Claude's tool use API**:

```python
import anthropic
import json
import webbrowser
from amazon_creatorsapi import AmazonCreatorsApi, Country
from dotenv import load_dotenv
import os

load_dotenv()

# ─── Amazon API Client ───────────────────────────────────────
amazon_api = AmazonCreatorsApi(
    credential_id=os.getenv("AMAZON_CREDENTIAL_ID"),
    credential_secret=os.getenv("AMAZON_CREDENTIAL_SECRET"),
    version="2.2",
    tag=os.getenv("AMAZON_PARTNER_TAG"),
    country=Country.US,
)

# ─── Tool Definitions ────────────────────────────────────────
TOOLS = [
    {
        "name": "search_products",
        "description": (
            "Search Amazon for products by keyword. Returns up to 10 "
            "products with ASIN, title, price, rating, and image URL."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "string",
                    "description": "Search query, e.g. 'Kleenex tissue paper'"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max results to return (1-10, default 5)"
                },
                "sort_by": {
                    "type": "string",
                    "enum": ["relevance", "price_low", "price_high", "rating", "newest"],
                    "description": "Sort order for results"
                }
            },
            "required": ["keywords"]
        }
    },
    {
        "name": "get_product_details",
        "description": (
            "Get detailed info about a specific product by ASIN, including "
            "description, features, images, and availability."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "asin": {
                    "type": "string",
                    "description": "Amazon ASIN (10-character product ID)"
                }
            },
            "required": ["asin"]
        }
    },
    {
        "name": "add_to_cart",
        "description": (
            "Generate an Amazon Add-to-Cart URL for one or more products. "
            "Returns a clickable link that adds items to the user's Amazon cart."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "asin": {"type": "string"},
                            "quantity": {"type": "integer", "default": 1}
                        },
                        "required": ["asin"]
                    },
                    "description": "List of items with ASIN and quantity"
                }
            },
            "required": ["items"]
        }
    },
    {
        "name": "view_cart",
        "description": "View items that have been queued for the cart in this session.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]

# ─── Tool Implementations ────────────────────────────────────
class ToolExecutor:
    def __init__(self, amazon_api, partner_tag):
        self.api = amazon_api
        self.partner_tag = partner_tag
        self.session_cart = []  # Track items added this session

    def search_products(self, keywords, max_results=5, sort_by="relevance"):
        sort_map = {
            "relevance": None, "price_low": "Price:LowToHigh",
            "price_high": "Price:HighToLow", "rating": "AvgCustomerReviews",
            "newest": "NewestArrivals"
        }
        try:
            results = self.api.search_items(
                keywords=keywords,
                item_count=min(max_results, 10),
                sort_by=sort_map.get(sort_by)
            )
            products = []
            for item in (results.items or []):
                price = None
                if item.offers and item.offers.listings:
                    price = item.offers.listings[0].price.amount
                products.append({
                    "asin": item.asin,
                    "title": item.item_info.title.display_value if item.item_info else "N/A",
                    "price": price,
                    "url": item.detail_page_url,
                    "image": (item.images.primary.large.url
                              if item.images and item.images.primary else None),
                })
            return {"products": products, "count": len(products)}
        except Exception as e:
            return {"error": str(e), "products": []}

    def get_product_details(self, asin):
        try:
            items = self.api.get_items([asin])
            if not items:
                return {"error": f"Product {asin} not found"}
            item = items[0]
            return {
                "asin": item.asin,
                "title": item.item_info.title.display_value if item.item_info else "N/A",
                "features": (item.item_info.features.display_values
                             if item.item_info and item.item_info.features else []),
                "price": (item.offers.listings[0].price.amount
                          if item.offers and item.offers.listings else None),
                "url": item.detail_page_url,
            }
        except Exception as e:
            return {"error": str(e)}

    def add_to_cart(self, items):
        base = "https://www.amazon.com/gp/aws/cart/add.html"
        params = [f"AssociateTag={self.partner_tag}"]
        for i, item in enumerate(items, 1):
            asin = item["asin"]
            qty = item.get("quantity", 1)
            params.append(f"ASIN.{i}={asin}")
            params.append(f"Quantity.{i}={qty}")
            self.session_cart.append({"asin": asin, "quantity": qty})
        url = f"{base}?{'&'.join(params)}"
        return {
            "cart_url": url,
            "message": "Click the link to add items to your Amazon cart.",
            "items_added": items
        }

    def view_cart(self):
        return {
            "items": self.session_cart,
            "total_items": sum(i["quantity"] for i in self.session_cart)
        }

    def execute(self, tool_name, tool_input):
        dispatch = {
            "search_products": self.search_products,
            "get_product_details": self.get_product_details,
            "add_to_cart": self.add_to_cart,
            "view_cart": self.view_cart,
        }
        fn = dispatch.get(tool_name)
        if not fn:
            return {"error": f"Unknown tool: {tool_name}"}
        return fn(**tool_input)
```

The agent loop itself is the critical piece. It sends the user's message to Claude, checks whether Claude wants to call a tool, executes that tool, feeds the result back, and repeats until Claude produces a final text response:

```python
class ShoppingAgent:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.model = "claude-sonnet-4-20250514"
        self.executor = ToolExecutor(amazon_api, os.getenv("AMAZON_PARTNER_TAG"))
        self.messages = []
        self.system = """You are a helpful Amazon shopping assistant. You can:
- Search for products when users describe what they want
- Show detailed product information
- Add items to their Amazon cart (generates a clickable link)
- Show their session cart

When a user says "add X to my cart", first search for the product,
present the top results, and ask which one they want unless the
request is very specific. Extract quantities, brands, and product
types from natural language. Always confirm before adding to cart."""

    def chat(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(10):  # Max tool-use turns
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=self.system,
                tools=TOOLS,
                messages=self.messages,
            )
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = self.executor.execute(block.name, block.input)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result)
                        })
                self.messages.append({"role": "user", "content": tool_results})
            else:
                # Final text response
                return next(
                    (b.text for b in response.content if hasattr(b, "text")),
                    "No response generated."
                )
        return "Maximum conversation turns reached."


def main():
    agent = ShoppingAgent()
    print("🛒 Amazon Shopping Assistant (type 'quit' to exit)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        response = agent.chat(user_input)
        print(f"\nAssistant: {response}\n")

if __name__ == "__main__":
    main()
```

When a user says *"add 3 boxes of Kleenex tissue paper to my cart,"* Claude automatically extracts the quantity (**3**), brand (**Kleenex**), and product type (**tissue paper**). It first calls `search_products(keywords="Kleenex tissue paper boxes")`, receives results with ASINs and prices, then either asks the user to pick from multiple matches or directly calls `add_to_cart(items=[{"asin": "B08XYZ...", "quantity": 3}])` if there's a clear best match. The agent returns a clickable Amazon URL that adds the item to the user's cart.

---

## OpenAI function calling follows the same pattern with minor syntax differences

The OpenAI implementation is structurally identical but uses slightly different API conventions. Tools are wrapped in `{"type": "function", "function": {...}}`, use `parameters` instead of `input_schema`, and tool results are sent as `{"role": "tool", "tool_call_id": ..., "content": ...}` messages:

```python
from openai import OpenAI
import json

client = OpenAI()

openai_tools = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search Amazon for products by keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Max results"}
                },
                "required": ["keywords"]
            }
        }
    },
    # ... same pattern for add_to_cart, get_product_details, view_cart
]

def openai_agent_loop(user_message, history, executor):
    history.append({"role": "user", "content": user_message})
    while True:
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "system", "content": "You are a shopping assistant."},
                      *history],
            tools=openai_tools,
        )
        msg = response.choices[0].message
        history.append(msg.to_dict())

        if response.choices[0].finish_reason == "tool_calls":
            for tc in msg.tool_calls:
                result = executor.execute(
                    tc.function.name, json.loads(tc.function.arguments)
                )
                history.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result)
                })
        else:
            return msg.content
```

The key structural differences between Claude and OpenAI are: Claude uses `stop_reason == "tool_use"` while OpenAI uses `finish_reason == "tool_calls"`; Claude embeds tool calls as `ToolUseBlock` objects within the content array while OpenAI puts them in a separate `tool_calls` attribute; and Claude returns tool results as part of user message content while OpenAI uses a dedicated `"role": "tool"` message type.

---

## Product search via the Amazon Creators API replaces the deprecated PA API

The `python-amazon-paapi` library (v6.x, by sergioteula) is the best-maintained Python wrapper, supporting both the legacy PA API 5.0 and the new Creators API through separate modules. **New projects should use the `amazon_creatorsapi` module** since PA API 5.0 endpoints shut down May 15, 2026.

Getting API access requires an **Amazon Associates account** (sign up at affiliate-program.amazon.com), generating 3 qualifying sales within 180 days for full approval, and creating API credentials in Associates Central under Tools → Product Advertising API. The Creators API also requires **at least 10 qualifying sales in the past 30 days** for access, and Amazon revokes API access after 30 consecutive days without qualifying sales.

Rate limits are strict: **1 request per second** and **8,640 requests per day** initially, scaling with affiliate revenue. Implement exponential backoff and aggressive caching:

```python
import time
from functools import lru_cache

@lru_cache(maxsize=256)
def cached_search(keywords: str, max_results: int = 5):
    """Cache search results for repeated queries (TTL handled externally)."""
    for attempt in range(3):
        try:
            return amazon_api.search_items(
                keywords=keywords, item_count=max_results
            )
        except Exception as e:
            if "TooManyRequests" in str(e) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise
```

The SearchItems operation supports filtering by `search_index` (category like "Electronics" or "Books"), `min_price`/`max_price` (in lowest currency unit — 3241 means $32.41), `min_reviews_rating`, `brand`, `condition` (New, Used, Refurbished), and sorting by price, rating, or newest arrivals. Each response returns up to **10 items** with ASINs, titles, prices, images, ratings, and detail page URLs. GetItems can look up **up to 10 ASINs per request** for detailed product information.

---

## The complete architecture ties everything together

The end-to-end system has four layers that connect the user's natural language to Amazon's product catalog and cart:

```
┌─────────────────────────────────────────────────────────┐
│  USER INTERFACE (CLI / Streamlit / FastAPI WebSocket)    │
└────────────────────────┬────────────────────────────────┘
                         │ user message
                         ▼
┌─────────────────────────────────────────────────────────┐
│  CONVERSATION MANAGER                                    │
│  • Session state (history, last search, cart items)      │
│  • Context window management                             │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│  LLM ENGINE (Claude / GPT-4.1 with tool definitions)    │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐    │
│  │search_products│ │get_details   │ │add_to_cart   │    │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘    │
└─────────┼────────────────┼────────────────┼─────────────┘
          ▼                ▼                ▼
┌──────────────────┐ ┌─────────────┐ ┌────────────────────┐
│ Amazon Creators  │ │ Product     │ │ Cart URL Generator  │
│ API (SearchItems,│ │ Cache       │ │ (ASIN → browser     │
│ GetItems)        │ │ (Redis/mem) │ │  redirect URL)      │
└──────────────────┘ └─────────────┘ └────────────────────┘
```

A typical conversation flow unfolds like this: the user types *"I need wireless earbuds under $40"* → Claude calls `search_products(keywords="wireless earbuds", max_price=4000)` → the tool executor queries the Amazon Creators API → results return with 5 products → Claude presents them with prices and ratings → the user says *"add the second one"* → Claude calls `add_to_cart(items=[{"asin": "B0CX...", "quantity": 1}])` → the tool generates `https://www.amazon.com/gp/aws/cart/add.html?AssociateTag=tag-20&ASIN.1=B0CX...&Quantity.1=1` → Claude responds with the clickable link.

**Authentication is elegantly sidestepped** in this architecture. The agent never needs the user's Amazon credentials. Product search uses the developer's Creators API credentials (server-side). Cart operations use the Add-to-Cart URL, which opens in the user's browser where they're already logged into Amazon. No cookies, session tokens, or OAuth flows with the user's Amazon account are required.

For session management, store conversation history and recent search results per user:

```python
from dataclasses import dataclass, field
import uuid

@dataclass
class ShoppingSession:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    conversation_history: list = field(default_factory=list)
    last_search_results: list = field(default_factory=list)
    cart_items: list = field(default_factory=list)

    def add_message(self, role: str, content):
        self.conversation_history.append({"role": role, "content": content})
```

The required Python dependencies for a complete implementation:

```
python-amazon-paapi>=6.1.0    # Amazon Creators API wrapper
anthropic>=0.40.0              # Claude SDK with tool use
python-dotenv>=1.0.0           # Credential management
pydantic>=2.0.0                # Data validation
cachetools>=5.3.0              # In-memory caching
streamlit>=1.30.0              # Optional: web UI
```

---

## Conclusion

Building a conversational Amazon shopping agent is entirely feasible with today's tooling, but the architecture must respect a hard constraint: **no official Amazon API lets you programmatically modify a buyer's cart**. The practical solution — and the only ToS-compliant one — chains three components: an LLM with tool use for natural language understanding, the Amazon Creators API for product search, and the Add-to-Cart URL scheme for cart operations. Claude and OpenAI both handle the NLU layer with near-identical tool-calling patterns, automatically extracting quantities, brands, and preferences from casual language. The agent loop pattern (LLM call → check for tool use → execute → feed result back → repeat) is the universal backbone. The most critical implementation detail is that new projects should build on the `amazon_creatorsapi` module rather than the legacy PA API 5.0, which shuts down in April 2026. No existing open-source project combines LLM tool use with Amazon product search into a complete conversational shopping agent — the code provided here represents a working starting point for a genuinely novel application.
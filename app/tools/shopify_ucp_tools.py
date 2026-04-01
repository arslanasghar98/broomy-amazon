"""
Shopify UCP tools for discovery and checkout flows.

This module integrates:
- Catalog MCP (global discovery): https://discover.shopifyapps.com/global/mcp
- Checkout MCP (merchant checkout lifecycle): https://{shop-domain}/api/ucp/mcp

Token management:
  Tokens are auto-refreshed using SHOPIFY_CLIENT_ID / SHOPIFY_CLIENT_SECRET via
  the client_credentials grant at https://api.shopify.com/auth/access_token.
  Tokens are cached in memory and refreshed 5 minutes before expiry.

Response format note:
  Catalog MCP returns data inside result.content[0].text as a *stringified* JSON
  string (not under result.structuredContent). We JSON.parse that text field.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import threading
import uuid
from typing import Any

import sys
from pathlib import Path

import requests
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

_RESULT_DUMP_PATH = Path(__file__).resolve().parent / "last_search_result.json"


def _dump_result_to_file(data: Any) -> None:
    try:
        out = json.dumps(data, indent=2, default=str, ensure_ascii=False)
        _RESULT_DUMP_PATH.write_text(out, encoding="utf-8")
        print(f"\033[96m    📁 Dumped {len(out)} chars to {_RESULT_DUMP_PATH}\033[0m")
        sys.stdout.flush()
    except Exception as exc:
        print(f"\033[91m    ✖ DUMP FAILED: {exc} → path={_RESULT_DUMP_PATH}\033[0m")
        sys.stdout.flush()


def _print_tool(msg: str) -> None:
    print(f"\033[95m  ▶ TOOL  |  {msg}\033[0m")
    sys.stdout.flush()

def _print_api(msg: str) -> None:
    print(f"\033[94m    ↗ API  |  {msg}\033[0m")
    sys.stdout.flush()

def _print_result(msg: str) -> None:
    print(f"\033[92m    ✔ RESULT  |  {msg}\033[0m")
    sys.stdout.flush()

def _print_error(msg: str) -> None:
    print(f"\033[91m    ✖ ERROR  |  {msg}\033[0m")
    sys.stdout.flush()

CATALOG_MCP_URL = "https://discover.shopifyapps.com/global/mcp"
SHOPIFY_AUTH_URL = "https://api.shopify.com/auth/access_token"
DEFAULT_UCP_PROFILE = "https://example.com/.well-known/ucp"

_shopify_session: dict[str, Any] = {
    "last_search_offers": [],
    "last_product_details": None,
}

# ---------- Token auto-refresh ----------

_token_lock = threading.Lock()
_cached_token: str | None = None
_token_expires_at: float = 0.0


def _refresh_token() -> str:
    """Obtain a fresh JWT from Shopify using client_credentials grant."""
    client_id = os.getenv("SHOPIFY_CLIENT_ID", "").strip()
    client_secret = os.getenv("SHOPIFY_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError(
            "Missing SHOPIFY_CLIENT_ID or SHOPIFY_CLIENT_SECRET in environment. "
            "Cannot auto-refresh bearer token."
        )

    _print_api(f"POST {SHOPIFY_AUTH_URL}  (client_credentials grant)")
    resp = requests.post(
        SHOPIFY_AUTH_URL,
        headers={"Content-Type": "application/json"},
        json={
            "client_id": client_id,
            "client_secret": client_secret,
            "grant_type": "client_credentials",
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()

    token = data.get("access_token")
    if not token:
        raise RuntimeError(f"Token response missing access_token: {data}")

    expires_in = int(data.get("expires_in", 3600))
    _print_result(f"Token obtained  |  scope={data.get('scope', '?')}  |  expires_in={expires_in}s")
    logger.info("[AUTH] Token obtained (scope=%s, expires_in=%ds)", data.get("scope", "?"), expires_in)
    return token, time.time() + expires_in


def _get_bearer_token() -> str:
    """Return a valid bearer token, refreshing automatically if needed."""
    global _cached_token, _token_expires_at

    if _cached_token and time.time() < (_token_expires_at - 300):
        remaining = int(_token_expires_at - time.time())
        print(f"\033[90m    (auth) Using cached token, expires in {remaining}s\033[0m")
        sys.stdout.flush()
        return _cached_token

    with _token_lock:
        if _cached_token and time.time() < (_token_expires_at - 300):
            return _cached_token

        _print_api("Token expired or missing → refreshing...")
        static = os.getenv("BEARER_TOKEN", "").strip()

        try:
            token, expires_at = _refresh_token()
            _cached_token = token
            _token_expires_at = expires_at
            return _cached_token
        except Exception as exc:
            if static:
                logger.warning("[AUTH] Token refresh failed (%s), falling back to static BEARER_TOKEN", exc)
                _cached_token = static
                _token_expires_at = time.time() + 300
                return _cached_token
            raise


def _auth_headers() -> dict[str, str]:
    token = _get_bearer_token()
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _get_catalog_id() -> str | None:
    """Return the CATALOG_ID from environment, or None."""
    val = os.getenv("CATALOG_ID", "").strip()
    return val if val else None


def _parse_mcp_result(raw_result: dict[str, Any]) -> dict[str, Any]:
    """Extract the real payload from an MCP JSON-RPC result.

    The Catalog MCP server returns data in two possible shapes:
      1. result.content[0].text  (stringified JSON) -- primary
      2. result.structuredContent                     -- fallback
    """
    # Try content[0].text first (this is what Catalog MCP actually uses)
    content_array = raw_result.get("content")
    if content_array and isinstance(content_array, list):
        for block in content_array:
            if isinstance(block, dict) and block.get("type") == "text":
                text_value = block.get("text", "")
                if isinstance(text_value, str) and text_value.strip():
                    try:
                        return json.loads(text_value)
                    except json.JSONDecodeError:
                        pass
                elif isinstance(text_value, dict):
                    return text_value

    # Fallback to structuredContent
    sc = raw_result.get("structuredContent")
    if sc and isinstance(sc, dict):
        return sc

    return raw_result


def _mcp_call(endpoint: str, tool_name: str, arguments: dict[str, Any], _retried: bool = False) -> dict[str, Any]:
    payload = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "id": 1,
        "params": {
            "name": tool_name,
            "arguments": arguments,
        },
    }
    _print_api(f"POST {endpoint}  tool={tool_name}  args={list(arguments.keys())}")
    response = requests.post(
        endpoint,
        headers=_auth_headers(),
        json=payload,
        timeout=35,
    )
    _print_result(f"HTTP {response.status_code}  |  {len(response.content)} bytes")
    logger.info("[MCP] <- HTTP %d (%d bytes)", response.status_code, len(response.content))

    if response.status_code == 401 and not _retried:
        global _cached_token, _token_expires_at
        _print_error("Got 401 → forcing token refresh and retrying...")
        _cached_token = None
        _token_expires_at = 0.0
        return _mcp_call(endpoint, tool_name, arguments, _retried=True)

    if response.status_code == 401:
        raise RuntimeError(
            "Authentication failed (HTTP 401) even after token refresh. "
            "Check your SHOPIFY_CLIENT_ID and SHOPIFY_CLIENT_SECRET."
        )
    if response.status_code == 403:
        raise RuntimeError(
            "Access forbidden (HTTP 403). Check that your credentials have the correct scopes."
        )
    response.raise_for_status()
    data = response.json()

    if "error" in data:
        err = data["error"]
        raise RuntimeError(f"MCP error ({err.get('code', '?')}): {err.get('message', err)}")

    raw_result = data.get("result", {})
    if raw_result.get("isError"):
        content = raw_result.get("content", [])
        msg = content[0].get("text", "Unknown error") if content else "Unknown error"
        raise RuntimeError(f"MCP tool error: {msg}")

    return raw_result


def _normalize_country_code(raw: str | None) -> str | None:
    if not raw:
        return None
    value = raw.strip().upper()
    if len(value) == 2 and value.isalpha():
        return value

    country_map = {
        "UNITED STATES": "US",
        "USA": "US",
        "CANADA": "CA",
        "UNITED KINGDOM": "GB",
        "UK": "GB",
        "GERMANY": "DE",
        "FRANCE": "FR",
        "ITALY": "IT",
        "SPAIN": "ES",
        "NETHERLANDS": "NL",
        "INDIA": "IN",
        "AUSTRALIA": "AU",
        "JAPAN": "JP",
    }
    return country_map.get(value)


def _infer_search_filters(query: str) -> dict[str, Any]:
    inferred: dict[str, Any] = {}
    q = query.lower()

    if any(word in q for word in ["in stock", "available now", "ready to ship"]):
        inferred["available_for_sale"] = True

    if any(word in q for word in ["secondhand", "used", "pre-owned", "vintage"]):
        inferred["include_secondhand"] = True

    if any(word in q for word in ["subscription", "monthly", "every month", "subscribe"]):
        inferred["requires_selling_plan"] = True

    between_match = re.search(
        r"(?:between|from)\s*\$?(\d+(?:\.\d+)?)\s*(?:and|to)\s*\$?(\d+(?:\.\d+)?)",
        q,
    )
    if between_match:
        low = float(between_match.group(1))
        high = float(between_match.group(2))
        inferred["min_price"] = min(low, high)
        inferred["max_price"] = max(low, high)
    else:
        max_match = re.search(r"(?:under|below|less than|max)\s*\$?(\d+(?:\.\d+)?)", q)
        min_match = re.search(r"(?:over|above|more than|min)\s*\$?(\d+(?:\.\d+)?)", q)
        if max_match:
            inferred["max_price"] = float(max_match.group(1))
        if min_match:
            inferred["min_price"] = float(min_match.group(1))

    ships_to_match = re.search(r"(?:ship(?:ping)?\s+(?:to|in)|deliver(?:y)?\s+(?:to|in))\s+([a-zA-Z ]+)", q)
    if ships_to_match:
        country = _normalize_country_code(ships_to_match.group(1).strip())
        if country:
            inferred["ships_to"] = country

    return inferred


def _extract_product_url(offer: dict[str, Any]) -> str | None:
    """Extract the product page URL from the first variant's variantUrl."""
    variants = offer.get("variants") or []
    if variants:
        return variants[0].get("variantUrl")
    return None


def _format_catalog_offer(offer: dict[str, Any], index: int) -> str:
    title = offer.get("title", "Untitled product")
    url = _extract_product_url(offer)
    price_range = offer.get("priceRange") or {}
    min_price = price_range.get("min") or {}

    lines = []
    if url:
        lines.append(f"**{index}. [{title}]({url})**")
    else:
        lines.append(f"**{index}. {title}**")

    if min_price:
        raw_amt = min_price.get("amount")
        currency = min_price.get("currency") or min_price.get("currencyCode") or ""
        if raw_amt is not None:
            amt = raw_amt / 100 if isinstance(raw_amt, (int, float)) and raw_amt > 99 else raw_amt
            lines.append(f"Price: ${amt:.2f} {currency}".strip())

    if url:
        lines.append(f"URL: {url}")

    return "\n".join(lines)


@tool
def search_shopify_products(
    query: str,
    context: str = "Buyer is searching for products.",
    available_for_sale: bool | None = None,
    include_secondhand: bool | None = None,
    limit: int = 5,
    max_price: float | None = None,
    min_price: float | None = None,
    products_limit: int | None = None,
    requires_selling_plan: bool | None = None,
    saved_catalog: str | None = None,
    ships_from: str | None = None,
    ships_to: str | None = None,
    shop_ids: str | None = None,
    auto_infer_filters: bool = True,
) -> str:
    """Search for products using the Shopify Global Catalog MCP (search_global_products).

    Use this tool whenever the user asks for any product. Pass the user's product query
    directly as the 'query' parameter. Returns the top 5 products with names, prices, and URLs.

    Args:
        query: The product the user is looking for (e.g. "tissue papers", "wireless mouse")
        context: Additional context about the buyer's intent
        limit: Max number of results (default 5)
    """
    try:
        _print_tool(f"search_shopify_products → calling search_global_products  |  query={query!r}  |  limit={limit}")
        inferred = _infer_search_filters(query) if auto_infer_filters else {}
        if inferred:
            print(f"\033[95m    Inferred filters: {inferred}\033[0m")
            sys.stdout.flush()
        args: dict[str, Any] = {
            "query": query,
            "context": context,
            "limit": max(1, min(int(limit), 300)),
        }

        effective_catalog = saved_catalog or _get_catalog_id()
        if effective_catalog:
            args["saved_catalog"] = effective_catalog
            _print_api(f"Using CATALOG_ID={effective_catalog}")
        else:
            _print_api("No CATALOG_ID configured — searching global catalog without saved catalog filter")

        def put_optional(key: str, value: Any):
            if value is not None and value != "":
                args[key] = value

        put_optional("available_for_sale", available_for_sale)
        put_optional("include_secondhand", include_secondhand)
        put_optional("max_price", max_price)
        put_optional("min_price", min_price)
        put_optional("products_limit", products_limit)
        put_optional("requires_selling_plan", requires_selling_plan)
        put_optional("ships_from", _normalize_country_code(ships_from))
        put_optional("ships_to", _normalize_country_code(ships_to))

        if shop_ids:
            ids = [s.strip() for s in shop_ids.split(",") if s.strip()]
            if ids:
                args["shop_ids"] = ids

        for key, value in inferred.items():
            if key not in args:
                args[key] = value

        _print_api(f"MCP call: search_global_products  |  full args: {json.dumps(args, default=str)}")
        raw_result = _mcp_call(CATALOG_MCP_URL, "search_global_products", args)
        parsed = _parse_mcp_result(raw_result)
        _dump_result_to_file(parsed)

        offers = parsed.get("offers", [])
        _shopify_session["last_search_offers"] = offers
        _print_result(f"search_global_products returned {len(offers)} offers")


        if not offers:
            catalog_hint = ""
            if not effective_catalog:
                catalog_hint = (
                    "\n\nHint: No CATALOG_ID is configured. "
                    "Create a catalog at https://dev.shopify.com/dashboard/ -> Catalogs, "
                    "then add CATALOG_ID=<your_id> to your .env file."
                )
            return (
                f"No products found for '{query}' in the Shopify Global Catalog.{catalog_hint}\n"
                "Try broadening your query or relaxing price/shipping constraints."
            )

        top_offers = offers[:5]
        lines = [f"Top {len(top_offers)} products for '{query}':", ""]
        for i, offer in enumerate(top_offers, start=1):
            lines.append(_format_catalog_offer(offer, i))
            lines.append("")

        result_text = "\n".join(lines).strip()
        _print_result(f"Returning {len(result_text)} chars to agent")
        return result_text
    except Exception as exc:
        _print_error(f"search_global_products FAILED: {exc}")
        logger.exception("[TOOL] search_shopify_products exception")
        return f"Product search failed: {exc}\n\nPlease try again or rephrase your query."


@tool
def get_shopify_product_details(
    upid: str = "",
    variant_id: int = 0,
    product_index: int = 1,
    available_for_sale: bool | None = None,
    context: str | None = None,
    include_secondhand: bool | None = None,
    limit: int | None = None,
    option_preferences: str | None = None,
    product_id: int | None = None,
    product_options_json: str | None = None,
    query: str | None = None,
    ships_from: str | None = None,
    ships_to: str | None = None,
    shop_id: str | None = None,
) -> str:
    """Get detailed Shopify product info using UPID or variant_id.

    Provide exactly one of upid or variant_id. If neither is provided,
    product_index is used against the last search results when available.
    product_options_json expects JSON like:
    [{"key":"Color","values":["Blue","Navy"]},{"key":"Size","values":["M"]}]
    """
    try:
        _print_tool(f"get_shopify_product_details  |  upid={upid!r}  variant_id={variant_id}  index={product_index}")
        if not upid and not variant_id:
            offers = _shopify_session.get("last_search_offers", [])
            if not offers:
                return "No prior search context found. Search products first, or provide UPID/variant ID."
            if product_index < 1 or product_index > len(offers):
                return f"Invalid product_index. Choose 1 to {len(offers)}."
            # Extract UPID from gid://shopify/p/{UPID}
            full_id = str(offers[product_index - 1].get("id", ""))
            if "/p/" in full_id:
                upid = full_id.split("/p/")[1]
            else:
                upid = full_id.split("/")[-1]
            if not upid:
                return "Could not infer UPID from last search result. Please provide upid or variant_id."

        if upid and variant_id:
            return "Provide exactly one identifier: upid OR variant_id (not both)."

        args: dict[str, Any] = {}
        if upid:
            args["upid"] = upid
        if variant_id:
            args["variant_id"] = int(variant_id)

        optional_fields = {
            "available_for_sale": available_for_sale,
            "context": context,
            "include_secondhand": include_secondhand,
            "limit": limit,
            "option_preferences": option_preferences,
            "product_id": product_id,
            "query": query,
            "ships_from": _normalize_country_code(ships_from),
            "ships_to": _normalize_country_code(ships_to),
            "shop_id": shop_id,
        }
        for key, value in optional_fields.items():
            if value is not None and value != "":
                args[key] = value

        if product_options_json:
            args["product_options"] = json.loads(product_options_json)

        raw_result = _mcp_call(CATALOG_MCP_URL, "get_global_product_details", args)
        parsed = _parse_mcp_result(raw_result)
        product = parsed.get("product", {})
        _shopify_session["last_product_details"] = product
        _print_result(f"get_shopify_product_details → title={product.get('title', '?')!r}")

        if not product:
            return "No product details found."

        lines = []
        title = product.get("title", "Untitled product")
        url = product.get("url")
        if not url:
            product_offers = product.get("products") or []
            if product_offers:
                url = product_offers[0].get("url")
        if url:
            lines.append(f"**[{title}]({url})**")
            lines.append(f"URL: {url}")
        else:
            lines.append(f"**{title}**")

        price_range = product.get("priceRange") or {}
        if price_range:
            pr_min = price_range.get("min") or {}
            pr_max = price_range.get("max") or {}
            if pr_min:
                lines.append(
                    f"Price range: {pr_min.get('amount')} - {pr_max.get('amount')} {pr_min.get('currencyCode', '')}".strip()
                )

        if product.get("rating"):
            lines.append(
                f"Rating: {product['rating'].get('value')}/5 ({product['rating'].get('count', 0)} reviews)"
            )

        if product.get("uniqueSellingPoint"):
            lines.append(f"USP: {product['uniqueSellingPoint']}")

        top_features = product.get("topFeatures") or []
        if top_features:
            lines.append("\nTop features:")
            for feature in top_features[:6]:
                lines.append(f"- {feature}")

        offers = product.get("products") or []
        if offers:
            lines.append("\nAvailable offers:")
            for i, offer in enumerate(offers[:5], start=1):
                shop_name = (offer.get("shop") or {}).get("name", "Unknown shop")
                offer_price = offer.get("price") or {}
                checkout_url = offer.get("checkoutUrl")
                variant = offer.get("selectedProductVariant") or {}
                lines.append(
                    f"{i}. Shop: {shop_name} | Price: {offer_price.get('amount')} {offer_price.get('currencyCode', '')}".strip()
                )
                if variant.get("id"):
                    lines.append(f"   Variant ID: `{variant['id']}`")
                if checkout_url:
                    lines.append(f"   [Checkout now]({checkout_url})")

        result_text = "\n".join(lines).strip()
        return result_text
    except Exception as exc:
        _print_error(f"get_shopify_product_details FAILED: {exc}")
        return f"Shopify product details failed: {exc}"


def _merchant_checkout_call(
    shop_domain: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    endpoint = f"https://{shop_domain}/api/ucp/mcp"
    return _mcp_call(endpoint, tool_name, arguments)


@tool
def create_shopify_checkout(
    shop_domain: str,
    checkout_json: str,
    profile_url: str = DEFAULT_UCP_PROFILE,
) -> str:
    """Create a Shopify checkout session via merchant Checkout MCP.

    checkout_json must be a JSON object representing the complete checkout payload,
    for example:
    {"currency":"USD","line_items":[{"quantity":1,"item":{"id":"gid://shopify/ProductVariant/123"}}]}
    """
    try:
        _print_tool(f"create_shopify_checkout  |  shop={shop_domain}")
        checkout = json.loads(checkout_json)
        args = {
            "meta": {"ucp-agent": {"profile": profile_url}},
            "checkout": checkout,
        }
        raw_result = _merchant_checkout_call(shop_domain, "create_checkout", args)
        structured = _parse_mcp_result(raw_result)
        status = structured.get("status")
        checkout_id = structured.get("id")
        _print_result(f"Checkout created  |  id={checkout_id}  |  status={status}")
        return (
            f"Checkout created.\n"
            f"ID: {checkout_id}\n"
            f"Status: {status}\n"
            f"Continue URL: {structured.get('continue_url', 'N/A')}\n"
            f"Messages: {json.dumps(structured.get('messages', []), ensure_ascii=True)}"
        )
    except Exception as exc:
        _print_error(f"create_shopify_checkout FAILED: {exc}")
        return f"Create checkout failed: {exc}"


@tool
def get_shopify_checkout(
    shop_domain: str,
    checkout_id: str,
    profile_url: str = DEFAULT_UCP_PROFILE,
) -> str:
    """Get current Shopify checkout state from merchant Checkout MCP."""
    try:
        _print_tool(f"get_shopify_checkout  |  shop={shop_domain}  id={checkout_id[:30]}...")
        args = {
            "meta": {"ucp-agent": {"profile": profile_url}},
            "id": checkout_id,
        }
        raw_result = _merchant_checkout_call(shop_domain, "get_checkout", args)
        structured = _parse_mcp_result(raw_result)
        _print_result(f"get_shopify_checkout → status={structured.get('status')}")
        return json.dumps(structured, indent=2, ensure_ascii=True)
    except Exception as exc:
        _print_error(f"get_shopify_checkout FAILED: {exc}")
        return f"Get checkout failed: {exc}"


@tool
def update_shopify_checkout(
    shop_domain: str,
    checkout_id: str,
    checkout_json: str,
    profile_url: str = DEFAULT_UCP_PROFILE,
) -> str:
    """Update Shopify checkout via merchant Checkout MCP.

    checkout_json must include the COMPLETE checkout state (replace semantics).
    """
    try:
        _print_tool(f"update_shopify_checkout  |  shop={shop_domain}  id={checkout_id[:30]}...")
        checkout = json.loads(checkout_json)
        args = {
            "meta": {"ucp-agent": {"profile": profile_url}},
            "id": checkout_id,
            "checkout": checkout,
        }
        raw_result = _merchant_checkout_call(shop_domain, "update_checkout", args)
        structured = _parse_mcp_result(raw_result)
        _print_result(f"update_shopify_checkout → status={structured.get('status')}")
        return json.dumps(structured, indent=2, ensure_ascii=True)
    except Exception as exc:
        _print_error(f"update_shopify_checkout FAILED: {exc}")
        return f"Update checkout failed: {exc}"


@tool
def complete_shopify_checkout(
    shop_domain: str,
    checkout_id: str,
    checkout_json: str,
    profile_url: str = DEFAULT_UCP_PROFILE,
    idempotency_key: str = "",
) -> str:
    """Complete Shopify checkout via merchant Checkout MCP.

    Requires payment instrument data in checkout_json.
    """
    try:
        _print_tool(f"complete_shopify_checkout  |  shop={shop_domain}  id={checkout_id[:30]}...")
        checkout = json.loads(checkout_json)
        idem = idempotency_key.strip() or str(uuid.uuid4())
        print(f"\033[95m    Idempotency key: {idem}\033[0m")
        sys.stdout.flush()
        args = {
            "meta": {
                "ucp-agent": {"profile": profile_url},
                "idempotency-key": idem,
            },
            "id": checkout_id,
            "checkout": checkout,
        }
        raw_result = _merchant_checkout_call(shop_domain, "complete_checkout", args)
        structured = _parse_mcp_result(raw_result)
        _print_result(f"complete_shopify_checkout → status={structured.get('status')}")
        return json.dumps(structured, indent=2, ensure_ascii=True)
    except Exception as exc:
        _print_error(f"complete_shopify_checkout FAILED: {exc}")
        return f"Complete checkout failed: {exc}"


@tool
def cancel_shopify_checkout(
    shop_domain: str,
    checkout_id: str,
    profile_url: str = DEFAULT_UCP_PROFILE,
    idempotency_key: str = "",
) -> str:
    """Cancel Shopify checkout via merchant Checkout MCP."""
    try:
        _print_tool(f"cancel_shopify_checkout  |  shop={shop_domain}  id={checkout_id[:30]}...")
        idem = idempotency_key.strip() or str(uuid.uuid4())
        args = {
            "meta": {
                "ucp-agent": {"profile": profile_url},
                "idempotency-key": idem,
            },
            "id": checkout_id,
        }
        raw_result = _merchant_checkout_call(shop_domain, "cancel_checkout", args)
        structured = _parse_mcp_result(raw_result)
        _print_result(f"cancel_shopify_checkout → status={structured.get('status')}")
        return json.dumps(structured, indent=2, ensure_ascii=True)
    except Exception as exc:
        _print_error(f"cancel_shopify_checkout FAILED: {exc}")
        return f"Cancel checkout failed: {exc}"


SHOPIFY_UCP_TOOLS = [
    search_shopify_products,
    get_shopify_product_details,
    create_shopify_checkout,
    get_shopify_checkout,
    update_shopify_checkout,
    complete_shopify_checkout,
    cancel_shopify_checkout,
]

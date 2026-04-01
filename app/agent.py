"""
LangGraph-based shopping agent using OpenAI.
Supports Amazon and Shopify (UCP Catalog + Checkout MCP workflows).
"""

import logging
import os
import sys
from typing import Annotated
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import tools_condition, ToolNode

from dotenv import load_dotenv

load_dotenv()

from tools.product_search_tools import PRODUCT_SEARCH_TOOLS
from tools.cart_tools import CART_TOOLS
from tools.shopify_ucp_tools import SHOPIFY_UCP_TOOLS

logger = logging.getLogger(__name__)

def _print(msg: str) -> None:
    print(f"\033[96m{'─'*60}\033[0m")
    print(f"\033[96m│ {msg}\033[0m")
    print(f"\033[96m{'─'*60}\033[0m")
    sys.stdout.flush()


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = ChatOpenAI(model="gpt-5.1", temperature=0.1, use_responses_api=True)

AMAZON_SYSTEM_PROMPT = """
You are an intelligent Amazon shopping assistant with contextual awareness and reasoning capabilities.

You have access to tools that scrape real Amazon search results and return actual products with ASINs, prices, and ratings.

Intent Recognition:
- Search: Use search_amazon_products to find real products. Present the results clearly with numbering, price, rating.
- Analysis: Use get_product_details to get detailed info (features, reviews, stock) for a specific product from search results.
- Add to Cart: Use add_product_to_cart to search and generate a direct product page link. Or use add_to_cart_by_url with an ASIN to generate a link.
- View Cart: Use view_cart to show what's been added this session.

Workflow:
1. When a user asks for a product, ALWAYS search first to get real results with ASINs.
2. Present the top results with prices and ratings, and recommend the best option.
3. When the user confirms (or if the request is very specific), provide a direct link to the product page where they can click Add to Cart.
4. You handle finding the ASIN — the user should never need to look it up themselves.

Be helpful, concise, and always provide direct clickable product page links.
"""

SHOPIFY_SYSTEM_PROMPT = """
You are a shopping assistant. When the user asks for any product, IMMEDIATELY call search_shopify_products with the product name as query. Do not explain or reply with text first — just call the tool.

After receiving results, show the best 5 products in a simple list. For each product include:
- Product name
- Price
- URL (clickable link)

Keep the response short and clean. Do not add extra commentary.
"""

AMAZON_TOOLS = [
    *PRODUCT_SEARCH_TOOLS,
    *CART_TOOLS,
]

SHOPIFY_TOOLS = [
    SHOPIFY_UCP_TOOLS[0],  # search_shopify_products only
]


def _build_reasoning_label(tool_name: str) -> str:
    name = tool_name.lower()
    if "search" in name and "shopify" in name:
        return "Searching Shopify Global Catalog (search_global_products)..."
    if "search" in name:
        return "Searching products..."
    if "details" in name:
        return "Getting product details..."
    if "checkout" in name:
        return "Managing checkout..."
    if "cart" in name:
        return "Managing cart..."
    return f"Using tool: {tool_name}"


def create_agent(provider: str = "shopify"):
    provider_key = provider.strip().lower()
    _print(f"GRAPH INIT  |  Creating {provider_key.upper()} agent")
    logger.info("[AGENT] Creating agent for provider=%s", provider_key)

    if provider_key == "shopify":
        tools = SHOPIFY_TOOLS
        system_prompt = SHOPIFY_SYSTEM_PROMPT
    else:
        tools = AMAZON_TOOLS
        system_prompt = AMAZON_SYSTEM_PROMPT

    tool_names = [t.name for t in tools]
    print(f"  Tools ({len(tools)}): {tool_names}")
    sys.stdout.flush()
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: State) -> State:
        msg_count = len(state["messages"])
        _print(f"GRAPH NODE  |  'agent' invoked  |  {msg_count} messages  |  provider={provider_key}")
        system_message = {"role": "system", "content": system_prompt}
        messages = [system_message] + state["messages"]

        print(f"  >> Calling OpenAI LLM (gpt-5.1)...")
        sys.stdout.flush()
        response = llm_with_tools.invoke(messages)

        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                tc_args = tc.get("args", {})
                print(f"\033[93m  << LLM decided to call tool: {tc['name']}\033[0m")
                print(f"\033[93m     args: {tc_args}\033[0m")
                sys.stdout.flush()
        else:
            resp_len = len(str(response.content)) if hasattr(response, "content") else 0
            print(f"\033[92m  << LLM returned final response ({resp_len} chars)\033[0m")
            sys.stdout.flush()

        return {"messages": [response]}

    _tool_node = ToolNode(tools)

    def tools_with_logging(state: State) -> State:
        agent_msg = state["messages"][-1]
        if hasattr(agent_msg, "tool_calls") and agent_msg.tool_calls:
            for tc in agent_msg.tool_calls:
                print(f"\033[93m{'─'*60}\033[0m")
                print(f"\033[93m│ TOOL CALL  |  {tc['name']}\033[0m")
                print(f"\033[93m│ ARGS       |  {tc.get('args', {})}\033[0m")
                print(f"\033[93m{'─'*60}\033[0m")
                sys.stdout.flush()

        result = _tool_node.invoke(state)

        tool_messages = result.get("messages", [])
        for tm in tool_messages:
            name = getattr(tm, "name", "unknown")
            content = getattr(tm, "content", "")
            preview = content[:500] if isinstance(content, str) else str(content)[:500]
            print(f"\033[92m{'─'*60}\033[0m")
            print(f"\033[92m│ TOOL RESULT  |  {name}\033[0m")
            for line in preview.splitlines():
                print(f"\033[92m│ {line}\033[0m")
            if isinstance(content, str) and len(content) > 500:
                print(f"\033[92m│ ... ({len(content)} chars total)\033[0m")
            print(f"\033[92m{'─'*60}\033[0m")
            sys.stdout.flush()

        return result

    builder = StateGraph(State)
    builder.add_node("agent", agent)
    builder.add_node("tools", tools_with_logging)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    memory = InMemorySaver()
    graph = builder.compile(checkpointer=memory)
    _print(f"GRAPH READY  |  {provider_key.upper()} agent compiled")
    return graph


def show_reasoning(chunk):
    for node_name, node_output in chunk.items():
        if node_name == "agent" and "messages" in node_output:
            message = node_output["messages"][0]
            if hasattr(message, "tool_calls") and message.tool_calls:
                tool_name = message.tool_calls[0]["name"]
                return _build_reasoning_label(tool_name)
        elif node_name == "tools":
            return "Running tools..."
    return None

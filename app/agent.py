"""
LangGraph-based Amazon shopping agent using OpenAI.
Same architecture as the reference repo (byo-agentic-browser-automation)
but using clickable URLs instead of Playwright browser automation.
"""

import os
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


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = ChatOpenAI(model="gpt-5.1", temperature=0.1, use_responses_api=True)

system_prompt = """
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

# Combine all tools (same pattern as reference repo)
amazon_tools = [
    *PRODUCT_SEARCH_TOOLS,
    *CART_TOOLS,
]

# Bind tools to the model
llm_with_tools = llm.bind_tools(amazon_tools)


def create_agent():
    def agent(state: State) -> State:
        system_message = {"role": "system", "content": system_prompt}
        messages = [system_message] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # Build the graph
    builder = StateGraph(State)

    # Add nodes
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(amazon_tools))

    # Add edges
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    # Add memory
    memory = InMemorySaver()

    return builder.compile(checkpointer=memory)


# Simple streaming function to show AI reasoning
def show_reasoning(chunk):
    for node_name, node_output in chunk.items():
        if node_name == "agent" and "messages" in node_output:
            message = node_output["messages"][0]
            if hasattr(message, "tool_calls") and message.tool_calls:
                tool_name = message.tool_calls[0]["name"]
                if "search" in tool_name:
                    return "Searching Amazon..."
                elif "cart" in tool_name:
                    return "Managing cart..."
                elif "details" in tool_name:
                    return "Getting product details..."
                else:
                    return f"Using tool: {tool_name}"
        elif node_name == "tools":
            return "Running tools..."
    return None

"""
Streamlit UI for multi-store Shopping Agent (Amazon + Shopify).
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
    force=True,
)

logger = logging.getLogger(__name__)

import streamlit as st
from agent import create_agent, show_reasoning


def extract_text(content) -> str:
    """Extract plain text from LLM response content.
    Handles both plain strings and list-of-blocks format from Responses API.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
            elif hasattr(block, "text"):
                parts.append(block.text)
        return "\n".join(parts)
    return str(content)

st.set_page_config(page_title="Shopping Assistant", page_icon="🛒", layout="wide")

# Session bootstrap
if "provider" not in st.session_state:
    st.session_state.provider = "Shopify"
    logger.info("[UI] Session initialized with default provider=Shopify")
if "agent" not in st.session_state:
    logger.info("[UI] Creating initial agent for provider=%s", st.session_state.provider)
    st.session_state.agent = create_agent(provider=st.session_state.provider.lower())
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit_session_shopify"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Header with provider switch
title_col, selector_col = st.columns([4, 1])
with title_col:
    st.title(f"🛒 {st.session_state.provider} Shopping Assistant")
    if st.session_state.provider == "Shopify":
        st.caption(
            "Search products, inspect details, and progress from discovery to checkout via UCP tools."
        )
    else:
        st.caption("Search products, get details, and add to cart — powered by GPT-5.1 + LangGraph")

with selector_col:
    selected_provider = st.selectbox(
        "Store",
        ["Shopify", "Amazon"],
        index=0 if st.session_state.provider == "Shopify" else 1,
    )

if selected_provider != st.session_state.provider:
    logger.info("[UI] Provider switched: %s -> %s", st.session_state.provider, selected_provider)
    st.session_state.provider = selected_provider
    st.session_state.agent = create_agent(provider=selected_provider.lower())
    st.session_state.thread_id = f"streamlit_session_{selected_provider.lower()}"
    st.session_state.chat_history = []
    st.rerun()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
chat_prompt = (
    "What are you looking for on Shopify?"
    if st.session_state.provider == "Shopify"
    else "What are you looking for on Amazon?"
)
if user_input := st.chat_input(chat_prompt):
    print(f"\n\033[96m{'═'*60}\033[0m")
    print(f"\033[96m║ NEW USER MESSAGE  |  provider={st.session_state.provider}\033[0m")
    print(f"\033[96m║ {user_input[:100]}\033[0m")
    print(f"\033[96m{'═'*60}\033[0m")
    sys.stdout.flush()

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=True)
        full_response = ""
        chunk_count = 0

        print(f"\033[96m│ Streaming agent response...\033[0m")
        sys.stdout.flush()

        for chunk in st.session_state.agent.stream(
            {"messages": [("user", user_input)]}, config
        ):
            chunk_count += 1
            reasoning = show_reasoning(chunk)
            if reasoning:
                logger.info("[UI] Stream chunk #%d: %s", chunk_count, reasoning)
                status.update(label=reasoning)

            if "agent" in chunk and "messages" in chunk["agent"]:
                message = chunk["agent"]["messages"][0]
                if hasattr(message, "content") and message.content:
                    if not (hasattr(message, "tool_calls") and message.tool_calls):
                        full_response = extract_text(message.content)

        print(f"\033[92m│ Stream complete  |  {chunk_count} chunks  |  {len(full_response)} chars\033[0m")
        print(f"\033[96m{'═'*60}\033[0m\n")
        sys.stdout.flush()
        status.update(label="Done!", state="complete", expanded=False)
        st.markdown(full_response)

    st.session_state.chat_history.append({"role": "assistant", "content": full_response})

# Sidebar
with st.sidebar:
    st.header("About")
    if st.session_state.provider == "Shopify":
        st.markdown(
            """
This assistant uses:
- **GPT-5.1** for natural language understanding
- **Shopify Catalog MCP** for global product discovery
- **Shopify UCP Checkout MCP** for checkout lifecycle operations
- **LangGraph** for agent orchestration

**How it works:**
1. Tell me what you want (budget/shipping/availability can be inferred)
2. I search Shopify and show real products with pricing + variant details
3. Pick one for details or checkout
4. Continue via checkout URL or Checkout MCP flow
"""
        )
    else:
        st.markdown(
            """
This assistant uses:
- **GPT-5.1** for natural language understanding
- **Web scraping** for real Amazon product data
- **Direct links** for Add to Cart
- **LangGraph** for agent orchestration

**How it works:**
1. Tell me what you're looking for
2. I search Amazon and show real products with prices
3. Pick one and I give you a direct link
4. Click the link -> Add to Cart on Amazon
"""
        )

    if st.button("Clear Chat"):
        logger.info("[UI] Chat cleared by user (provider=%s)", st.session_state.provider)
        st.session_state.chat_history = []
        st.session_state.agent = create_agent(provider=st.session_state.provider.lower())
        st.session_state.thread_id = f"streamlit_session_{st.session_state.provider.lower()}"
        st.rerun()

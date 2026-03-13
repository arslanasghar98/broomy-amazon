"""
Streamlit UI for Amazon Shopping Agent.
"""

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

st.set_page_config(page_title="Amazon Shopping Assistant", page_icon="🛒", layout="wide")

st.title("🛒 Amazon Shopping Assistant")
st.caption("Search products, get details, and add to cart — powered by GPT-5.1 + LangGraph")

# Initialize agent and state
if "agent" not in st.session_state:
    st.session_state.agent = create_agent()
    st.session_state.thread_id = "streamlit_session"
    st.session_state.chat_history = []

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if user_input := st.chat_input("What are you looking for on Amazon?"):
    # Show user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream agent response
    with st.chat_message("assistant"):
        status = st.status("Thinking...", expanded=True)
        full_response = ""

        for chunk in st.session_state.agent.stream(
            {"messages": [("user", user_input)]}, config
        ):
            # Show tool usage in status
            reasoning = show_reasoning(chunk)
            if reasoning:
                status.update(label=reasoning)

            # Capture final response
            if "agent" in chunk and "messages" in chunk["agent"]:
                message = chunk["agent"]["messages"][0]
                if hasattr(message, "content") and message.content:
                    if not (hasattr(message, "tool_calls") and message.tool_calls):
                        full_response = extract_text(message.content)

        status.update(label="Done!", state="complete", expanded=False)
        st.markdown(full_response)

    st.session_state.chat_history.append({"role": "assistant", "content": full_response})

# Sidebar
with st.sidebar:
    st.header("About")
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
4. Click the link → Add to Cart on Amazon
"""
    )

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.session_state.agent = create_agent()
        st.session_state.thread_id = "streamlit_session"
        st.rerun()

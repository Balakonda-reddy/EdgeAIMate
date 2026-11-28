"""Streamlit chat UI. Talks only to the ModelProvider interface."""

import logging
import os
import uuid

import streamlit as st

from providers import get_provider
from providers.base import ProviderError

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

st.set_page_config(page_title="EdgeAIMate", page_icon="🤝")

MODES = ["Chat", "Code"]
SYSTEM_PROMPTS = {
    "Chat": "You are a helpful assistant.",
    "Code": "You are a helpful programming assistant. Prefer short code examples in fenced blocks.",
}
AUTO = "Auto"
THINKING_LEVELS = ["Low", "Medium", "High"]
WELCOME = "Use **Chat** for questions and everyday queries, and **Code** for programming help."

# Layout tweaks: full-width mode toggle, and model/thinking selectors drawn inside
# the message box (the input is made taller and the selector row is pulled up into it).
CSS = """
<style>
.st-key-mode,
.st-key-mode > div,
.st-key-mode [data-testid="stButtonGroup"],
.st-key-mode [data-testid="stButtonGroup"] > div { width: 100%; }
.st-key-mode [data-testid="stButtonGroup"] > div {
    display: flex; gap: 0.25rem; padding: 0.25rem;
    background: rgba(128, 128, 128, 0.15); border-radius: 0.6rem;
}
.st-key-mode [data-testid^="stBaseButton-segmented_control"] {
    flex: 1 1 0; justify-content: center; padding: 0.45rem 0;
    border: none; border-radius: 0.45rem; background: transparent; color: inherit;
}
.st-key-mode [data-testid="stBaseButton-segmented_controlActive"] {
    background: var(--background-color, #fff); font-weight: 600;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.15);
}
.st-key-composer [data-testid="stChatInput"] > div {
    min-height: 6.5rem; align-items: flex-start;
}
.st-key-composer [data-testid="stChatInputSubmitButton"] { align-self: flex-end; }
.st-key-selectors {
    position: relative; z-index: 5; margin-top: -3.6rem; padding-left: 0.9rem;
    padding-bottom: 0.9rem; width: 75%;
}
.st-key-selectors [data-baseweb="select"] > div {
    background: transparent; border-radius: 999px; min-height: 2rem;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def new_chat(mode: str) -> None:
    chat_id = uuid.uuid4().hex
    st.session_state.chats[chat_id] = {"title": "New chat", "messages": [], "mode": mode}
    st.session_state.current = chat_id


def ensure_chat_for_mode(mode: str) -> None:
    """Make sure the open chat belongs to `mode`; reuse an empty one or start a new one."""
    chats = st.session_state.chats
    current = chats.get(st.session_state.current)
    if current and current["mode"] == mode:
        return
    for chat_id, item in reversed(list(chats.items())):
        if item["mode"] == mode and not item["messages"]:
            st.session_state.current = chat_id
            return
    new_chat(mode)


# Chat history lives in session state (lost when the browser tab is refreshed).
if "chats" not in st.session_state:
    st.session_state.chats = {}
    st.session_state.current = None

try:
    base_provider = get_provider()
except ProviderError as exc:
    st.error(str(exc))
    st.stop()


def installed_models() -> list[str]:
    try:
        return base_provider.list_models()
    except ProviderError:
        return []


with st.sidebar:
    mode = st.segmented_control(
        "Mode", MODES, default="Chat", key="mode", label_visibility="collapsed"
    )
    mode = mode or "Chat"
    ensure_chat_for_mode(mode)

    if st.button("＋ New chat", use_container_width=True):
        new_chat(mode)
        st.rerun()

    st.caption("History")
    for chat_id, item in reversed(list(st.session_state.chats.items())):
        if item["mode"] != mode or not item["messages"]:
            continue
        if st.button(
            item["title"],
            key=f"chat_{chat_id}",
            use_container_width=True,
            type="primary" if chat_id == st.session_state.current else "secondary",
        ):
            st.session_state.current = chat_id
            st.rerun()

chat = st.session_state.chats[st.session_state.current]
st.title("Meet EdgeAIMate 👋")
st.caption("Your private AI agent. It runs entirely on your own machine, with no cloud and no data leaving.")
if not chat["messages"]:
    st.markdown(f"##### {WELCOME}")

for message in chat["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input box with model and thinking selectors, pinned to the bottom.
with st.bottom:
    with st.container(key="composer"):
        prompt = st.chat_input(f"Message {mode}")
        with st.container(key="selectors"):
            model_col, think_col, _ = st.columns([2, 3, 3])
            choice = model_col.selectbox(
                "Model", [AUTO] + installed_models(), label_visibility="collapsed"
            )
            think_col.selectbox(
                "Thinking",
                THINKING_LEVELS,
                index=1,
                format_func=lambda level: f"Thinking: {level}",
                label_visibility="collapsed",
            )

provider = base_provider if choice == AUTO else get_provider(choice)

if prompt is not None:
    text = prompt.strip()
    try:
        provider.health_check()
        health_error = None
    except ProviderError as exc:
        health_error = str(exc)
    if not text:
        st.warning("Please enter a message.")
    elif health_error:
        st.error(health_error)
    else:
        chat["messages"].append({"role": "user", "content": text})
        with st.chat_message("user"):
            st.markdown(text)
        with st.chat_message("assistant"):
            try:
                payload = [{"role": "system", "content": SYSTEM_PROMPTS[mode]}] + chat["messages"]
                with st.spinner("Thinking (CPU inference can be slow)..."):
                    reply = st.write_stream(provider.chat_stream(payload))
                chat["messages"].append({"role": "assistant", "content": reply})
                if chat["title"] == "New chat":
                    chat["title"] = text[:30] + ("…" if len(text) > 30 else "")
                    st.rerun()
            except ProviderError as exc:
                # Drop the unanswered user message so history stays consistent.
                chat["messages"].pop()
                st.error(str(exc))

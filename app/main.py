"""Streamlit entrypoint: RAG Chat + Evaluation Dashboard (DEC-002)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="RAG Answer Quality Lab", page_icon="📚", layout="wide"
)

from app import chatbot, dashboard  # noqa: E402
from app.components import inject_theme  # noqa: E402

inject_theme()
page = st.session_state.get("nav_page", "chat")
if page == "dashboard":
    dashboard.render()
else:
    chatbot.render()

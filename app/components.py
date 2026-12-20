"""Shared Streamlit UI helpers and theme."""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.config import Paths, Settings, load_settings  # noqa: E402
from src.models import Answer  # noqa: E402
from src.pipeline import AppContext, build_context  # noqa: E402
from src.storage.mongo import new_session_id  # noqa: E402

LAYERS_SVG = (
    "<svg viewBox='0 0 24 24' width='22' height='22' fill='none' stroke='currentColor' "
    "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M12 3 3 8l9 5 9-5-9-5Z'/><path d='m3 13 9 5 9-5'/>"
    "<path d='m3 18 9 4 9-4'/></svg>"
)
DOC_SVG = (
    "<svg viewBox='0 0 24 24' width='22' height='22' fill='none' stroke='currentColor' "
    "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7Z'/>"
    "<path d='M14 2v5h5'/><path d='M9 13h6M9 17h4'/></svg>"
)
CHAT_SVG = (
    "<svg viewBox='0 0 24 24' width='22' height='22' fill='none' stroke='currentColor' "
    "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M21 15a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2Z'/></svg>"
)
TARGET_SVG = (
    "<svg viewBox='0 0 24 24' width='22' height='22' fill='none' stroke='currentColor' "
    "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
    "<circle cx='12' cy='12' r='9'/><circle cx='12' cy='12' r='5'/>"
    "<circle cx='12' cy='12' r='1.5' fill='currentColor'/></svg>"
)
SHIELD_SVG = (
    "<svg viewBox='0 0 24 24' width='22' height='22' fill='none' stroke='currentColor' "
    "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M12 3 5 6v5c0 4.5 2.9 8.2 7 10 4.1-1.8 7-5.5 7-10V6l-7-3Z'/>"
    "<path d='m9 12 2 2 4-4'/></svg>"
)
USER_SVG = (
    "<svg viewBox='0 0 24 24' width='18' height='18' fill='none' stroke='currentColor' "
    "stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'>"
    "<circle cx='12' cy='8' r='3.5'/><path d='M5 20a7 7 0 0 1 14 0'/></svg>"
)

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --primary: #6C4DF6;
  --primary-soft: #EEE9FF;
  --ink: #161A35;
  --muted: #666D8C;
  --line: #E6E8F4;
}

html, body, .stApp {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}

.stApp button, .stApp input, .stApp textarea, .stApp select,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stTabs"], .stApp [data-testid="stDataFrame"] {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}

[data-testid="stIconMaterial"] {
  font-family: 'Material Symbols Rounded', sans-serif !important;
}

.stApp {
  background: #F7F8FC;
  color: var(--ink);
}

header[data-testid="stHeader"] {
  background: transparent;
  height: 0;
}

[data-testid="stToolbar"], [data-testid="stDecoration"] {
  display: none;
}

.block-container {
  padding: 1.5rem 2.2rem 2.5rem 2.2rem !important;
  max-width: 1560px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #1B0E45 0%, #26145F 52%, #1A0D45 100%);
  border-right: 0;
  box-shadow: 6px 0 28px rgba(22, 13, 70, 0.18);
}

section[data-testid="stSidebar"] > div {
  background: transparent;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding: 1.2rem 0.9rem 1.1rem 0.9rem;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: #E8E3FF;
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapsedControl"] button {
  color: #FFFFFF;
  background: rgba(255, 255, 255, 0.08);
  border: 0;
}

.sidebar-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.35rem 0.55rem 1.15rem;
}

.brand-mark {
  width: 42px;
  height: 42px;
  border-radius: 13px;
  background: linear-gradient(135deg, #7C5CFF, #5A39E8);
  display: flex;
  align-items: center;
  justify-content: center;
  color: #FFFFFF;
  box-shadow: 0 8px 22px rgba(0, 0, 0, 0.25);
  flex: 0 0 42px;
}

.brand-text {
  color: #FFFFFF;
  font-size: 1.05rem;
  font-weight: 700;
  line-height: 1.15;
  letter-spacing: -0.02em;
}

section[data-testid="stSidebar"] .stButton {
  margin-bottom: 0.4rem;
}

section[data-testid="stSidebar"] .stButton button {
  width: 100%;
  min-height: 2.85rem;
  border-radius: 13px;
  padding: 0.65rem 0.9rem;
  font-weight: 600;
  font-size: 0.9rem;
  justify-content: flex-start;
  border: 0;
  transition: all 0.15s ease;
}

section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #6A48F5 0%, #8563FF 100%) !important;
  color: #FFFFFF !important;
  box-shadow: 0 8px 22px rgba(0, 0, 0, 0.22);
}

section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
  background: transparent !important;
  color: #D9D2F7 !important;
}

section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255, 255, 255, 0.09) !important;
  color: #FFFFFF !important;
}

.sidebar-spacer {
  height: 46vh;
  min-height: 140px;
}

.corpus-card {
  background: linear-gradient(155deg, rgba(108, 77, 246, 0.45), rgba(35, 20, 93, 0.85));
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 18px;
  padding: 1rem;
  color: #FFFFFF;
  margin-top: 0.6rem;
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.2);
}

.corpus-top {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  margin-bottom: 0.8rem;
}

.corpus-icon {
  width: 40px;
  height: 40px;
  border-radius: 11px;
  background: rgba(255, 255, 255, 0.14);
  display: flex;
  align-items: center;
  justify-content: center;
  color: #FFFFFF;
  flex: 0 0 40px;
}

.corpus-title-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem;
}

.corpus-title {
  font-size: 0.92rem;
  font-weight: 700;
}

.corpus-check {
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #35D399;
  color: #0D3D2D;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.7rem;
  font-weight: 800;
}

.corpus-subtitle {
  color: #D7D0F5;
  font-size: 0.76rem;
  margin-top: 0.1rem;
}

.corpus-progress-label {
  color: #E5E0FF;
  font-size: 0.72rem;
  font-weight: 600;
  margin-bottom: 0.35rem;
}

.corpus-progress {
  height: 8px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.15);
  overflow: hidden;
}

.corpus-progress > div {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #8A6AFF, #B69BFF);
}

/* Header */
.app-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  margin-bottom: 1.25rem;
}

.app-header h1 {
  margin: 0;
  font-size: 2rem;
  line-height: 1.1;
  letter-spacing: -0.035em;
  font-weight: 800;
  color: var(--ink);
}

.app-header p {
  margin: 0.35rem 0 0;
  color: var(--muted);
  font-size: 0.92rem;
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  padding-top: 0.15rem;
}

.header-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  border: 1px solid #DCD5FA;
  background: #F1EDFF;
  color: #5B3EE2;
  border-radius: 11px;
  padding: 0.5rem 0.75rem;
  font-size: 0.78rem;
  font-weight: 600;
  white-space: nowrap;
}

.header-icon {
  width: 36px;
  height: 36px;
  border-radius: 50%;
  background: #FFFFFF;
  border: 1px solid var(--line);
  color: #2D3154;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.9rem;
}

/* Header action buttons */
.st-key-header_docs button {
  width: 100%;
  min-height: 36px;
  border-radius: 11px;
  border: 1px solid #DCD5FA;
  background: #F1EDFF;
  color: #5B3EE2;
  padding: 0.25rem 0.75rem;
  font-size: 0.78rem;
  font-weight: 600;
  white-space: nowrap;
}

.st-key-header_docs button:hover {
  background: #E6DFFF;
  border-color: #C9BEF7;
  color: #4E32D8;
}

.st-key-header_source button,
.st-key-header_theme button {
  width: 36px;
  height: 36px;
  min-height: 36px;
  border-radius: 50%;
  padding: 0;
  background: #FFFFFF;
  border: 1px solid var(--line);
  color: #2D3154;
}

.st-key-header_source button:hover,
.st-key-header_theme button:hover {
  background: #F1EDFF;
  border-color: #DCD5FA;
  color: #5B3EE2;
}

/* Metric cards */
.metric-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1rem;
  margin-bottom: 1.15rem;
}

.metric-card {
  display: flex;
  align-items: center;
  gap: 0.9rem;
  min-height: 94px;
  padding: 1rem 1.05rem;
  border-radius: 18px;
  border: 1px solid rgba(255, 255, 255, 0.7);
  box-shadow: 0 8px 24px rgba(38, 42, 95, 0.04);
}

.metric-card.purple { background: linear-gradient(135deg, #F1EDFF, #ECE7FF); }
.metric-card.blue { background: linear-gradient(135deg, #EAF3FF, #E3EEFF); }
.metric-card.mint { background: linear-gradient(135deg, #E8FAF1, #DDF7EA); }
.metric-card.violet { background: linear-gradient(135deg, #F1EEFF, #E9E5FF); }

.metric-icon {
  width: 44px;
  height: 44px;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.72);
  display: flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 44px;
}

.metric-card.purple .metric-icon, .metric-card.violet .metric-icon { color: #6C4DF6; }
.metric-card.blue .metric-icon { color: #2F7DF6; }
.metric-card.mint .metric-icon { color: #18A66F; }

.metric-body { min-width: 0; flex: 1; }

.metric-value {
  font-size: 1.5rem;
  font-weight: 800;
  line-height: 1.15;
  color: var(--ink);
  letter-spacing: -0.02em;
}

.metric-label {
  margin-top: 0.18rem;
  color: #565D7C;
  font-size: 0.78rem;
  font-weight: 500;
}

.metric-badge {
  align-self: flex-start;
  margin-left: 0.2rem;
  padding: 0.22rem 0.5rem;
  border-radius: 8px;
  background: #DDF7E9;
  color: #0E9F6E;
  font-size: 0.68rem;
  font-weight: 700;
}

/* Panels */
.st-key-chat_panel, .st-key-context_panel, .st-key-dashboard_panel, .st-key-dashboard-top {
  background: #FFFFFF;
  border: 1px solid var(--line);
  border-radius: 22px;
  padding: 1.05rem 1.15rem 1.1rem;
  box-shadow: 0 14px 36px rgba(27, 31, 78, 0.055);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 1.4rem;
  border-bottom: 1px solid #EDEFF8;
  margin-bottom: 0.9rem;
}

.stTabs [data-baseweb="tab"] {
  height: auto;
  padding: 0.15rem 0.05rem 0.65rem;
  background: transparent;
  color: #737995;
  font-size: 0.86rem;
  font-weight: 600;
}

.stTabs [aria-selected="true"] {
  color: var(--primary) !important;
}

.stTabs [data-baseweb="tab-border"] { display: none; }

.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--primary);
  height: 2px;
  border-radius: 2px;
}

/* Chat messages */
.chat-empty {
  border: 1px dashed #DADDF0;
  border-radius: 16px;
  background: #FAFAFF;
  padding: 1.5rem 1rem;
  text-align: center;
  color: #737A98;
  font-size: 0.86rem;
  margin-bottom: 1rem;
}

.chat-empty strong {
  display: block;
  color: #272C4D;
  font-size: 0.95rem;
  margin-bottom: 0.25rem;
}

.chat-row {
  display: flex;
  align-items: flex-start;
  gap: 0.65rem;
  margin-bottom: 0.85rem;
}

.chat-row.user { justify-content: flex-end; }

.avatar {
  width: 36px;
  height: 36px;
  flex: 0 0 36px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.user-avatar {
  border-radius: 50%;
  background: #EEE9FF;
  color: #6C4DF6;
  order: 2;
}

.bot-avatar {
  border-radius: 12px;
  background: linear-gradient(135deg, #6C4DF6, #9A7BFF);
  color: #FFFFFF;
  box-shadow: 0 6px 16px rgba(108, 77, 246, 0.25);
}

.user-bubble {
  max-width: 82%;
  background: linear-gradient(135deg, #F1EDFF, #EAE4FF);
  border: 1px solid #E0D9FF;
  border-radius: 16px 16px 4px 16px;
  padding: 0.8rem 0.95rem;
  color: #202444;
  font-size: 0.88rem;
  line-height: 1.5;
  font-weight: 500;
}

.msg-time {
  display: block;
  text-align: right;
  color: #7D83A1;
  font-size: 0.68rem;
  margin-top: 0.35rem;
}

[class*="st-key-assistant_bubble_"] {
  background: #FFFFFF;
  border: 1px solid #E6E9F5;
  border-radius: 4px 16px 16px 16px;
  padding: 0.85rem 1rem;
  box-shadow: 0 4px 14px rgba(32, 38, 90, 0.04);
}

[class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"] p {
  color: #252A4A;
  font-size: 0.88rem;
  line-height: 1.55;
}

[class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"] ul,
[class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"] ol {
  color: #252A4A;
  font-size: 0.86rem;
}

.sources-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.4rem;
  border-top: 1px solid #EEF0F8;
  margin-top: 0.25rem;
  padding-top: 0.6rem;
}

.sources-label {
  color: #6D7392;
  font-size: 0.74rem;
  font-weight: 600;
  margin-right: 0.15rem;
}

.source-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  background: #F5F3FF;
  border: 1px solid #E0D9FF;
  color: #4E3AB8;
  border-radius: 8px;
  padding: 0.26rem 0.45rem;
  font-size: 0.7rem;
  font-weight: 600;
}

/* Inputs and buttons */
[data-testid="stTextInputRootElement"] {
  border-radius: 12px !important;
  border: 1px solid #DDE0EE !important;
  background: #FFFFFF !important;
  min-height: 2.85rem;
  padding: 0 0.75rem !important;
}

[data-testid="stTextInputRootElement"]:focus-within {
  border-color: var(--primary) !important;
  box-shadow: 0 0 0 3px rgba(108, 77, 246, 0.12) !important;
}

[data-testid="stTextInputField"] {
  color: #202444 !important;
  background: transparent !important;
  font-size: 0.86rem !important;
}

[data-testid="stTextInputField"]::placeholder {
  color: #9AA0BC !important;
}

.stSelectbox [data-baseweb="select"] > div {
  border-radius: 12px !important;
  border-color: #DDE0EE !important;
  background: #FFFFFF !important;
  color: #202444 !important;
  font-size: 0.86rem !important;
}

.stFormSubmitButton button {
  min-height: 2.85rem;
  border-radius: 12px;
  border: 0;
  background: linear-gradient(135deg, #6C4DF6, #8C6AFF) !important;
  color: #FFFFFF !important;
  font-weight: 700;
  box-shadow: 0 7px 18px rgba(108, 77, 246, 0.25);
}

.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
  border: 0;
  background: linear-gradient(135deg, #6C4DF6, #8C6AFF);
  color: #FFFFFF;
}

[data-testid="stFileUploaderDropzone"] {
  background: #FAFAFF;
  border: 1px dashed #CFC8F5;
  border-radius: 14px;
}

/* Context panel */
.context-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  margin-bottom: 0.65rem;
}

.context-title {
  color: #1C203F;
  font-size: 0.92rem;
  font-weight: 700;
}

.k-pill {
  background: #F1EDFF;
  color: #6143E8;
  border-radius: 8px;
  padding: 0.22rem 0.5rem;
  font-size: 0.72rem;
  font-weight: 700;
}

.chunk-scroll {
  max-height: 390px;
  overflow-y: auto;
  padding-right: 0.2rem;
}

.chunk-card {
  display: flex;
  gap: 0.65rem;
  border: 1px solid #E7E9F4;
  background: #FFFFFF;
  border-radius: 14px;
  padding: 0.7rem 0.72rem;
  margin-bottom: 0.55rem;
}

.chunk-num {
  width: 28px;
  height: 28px;
  border-radius: 9px;
  background: #F0EDFF;
  color: #6C4DF6;
  font-size: 0.76rem;
  font-weight: 800;
  display: flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 28px;
}

.chunk-body { min-width: 0; flex: 1; }

.chunk-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.45rem;
  margin-bottom: 0.2rem;
}

.chunk-file {
  color: #242846;
  font-size: 0.78rem;
  font-weight: 700;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.chunk-page {
  color: #8A90AC;
  font-size: 0.7rem;
  font-weight: 500;
  margin-left: 0.2rem;
}

.chunk-score {
  background: #E7F9F0;
  color: #0E9F6E;
  border-radius: 8px;
  padding: 0.16rem 0.42rem;
  font-size: 0.7rem;
  font-weight: 700;
  flex: 0 0 auto;
}

.chunk-text {
  color: #525878;
  font-size: 0.75rem;
  line-height: 1.45;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

[data-testid="stExpander"] {
  border: 1px solid #E7E9F4;
  border-radius: 14px;
  background: #FFFFFF;
  box-shadow: none;
  margin-top: 0.4rem;
}

[data-testid="stExpander"] summary {
  font-weight: 700;
  color: #202445;
  font-size: 0.84rem;
}

.details-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem 0.8rem;
  padding: 0.15rem 0 0.1rem;
}

.detail-label {
  color: #8A90AC;
  font-size: 0.67rem;
  margin-bottom: 0.15rem;
}

.detail-value {
  color: #1F2344;
  font-size: 0.78rem;
  font-weight: 700;
  overflow-wrap: anywhere;
}

.empty-state {
  border: 1px dashed #DADDF0;
  border-radius: 16px;
  background: #FAFAFF;
  padding: 1.4rem 1rem;
  text-align: center;
  color: #757B98;
  font-size: 0.84rem;
}

.empty-state strong {
  display: block;
  color: #2A2F50;
  font-size: 0.93rem;
  margin-bottom: 0.25rem;
}

.citation-card {
  border: 1px solid #E7E9F4;
  border-radius: 13px;
  padding: 0.65rem 0.75rem;
  margin-bottom: 0.5rem;
  display: flex;
  align-items: center;
  gap: 0.6rem;
}

.citation-label {
  background: #F0EDFF;
  color: #6C4DF6;
  border-radius: 8px;
  padding: 0.2rem 0.45rem;
  font-size: 0.72rem;
  font-weight: 800;
}

.citation-file {
  color: #222645;
  font-size: 0.8rem;
  font-weight: 600;
}

.citation-meta {
  color: #8A90AC;
  font-size: 0.7rem;
  margin-left: auto;
  text-align: right;
}

/* Dashboard helpers */
.section-title {
  color: #1C203F;
  font-size: 1rem;
  font-weight: 700;
  margin-bottom: 0.2rem;
}

.section-caption {
  color: #707692;
  font-size: 0.78rem;
  margin-bottom: 0.7rem;
}

@media (max-width: 1000px) {
  .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .app-header { flex-direction: column; }
  .header-actions { padding-top: 0; }
}

@media (max-width: 640px) {
  .metric-grid { grid-template-columns: 1fr; }
  .details-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

DARK_CSS = """
:root {
  --ink: #ECEDF9;
  --muted: #A7ADC9;
  --line: #2B2E4A;
  --primary-soft: #2A2452;
}

.stApp {
  background: #0F1020;
  color: var(--ink);
}

/* Headings, paragraphs, list items, links */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,
.stApp [data-testid="stMarkdownContainer"] h4,
.stApp [data-testid="stSubheader"],
.stApp [data-testid="stHeading"] * {
  color: #ECEDF9;
}

.stApp [data-testid="stMarkdownContainer"] a {
  color: #B9A8FF;
}

.stApp [data-testid="stMarkdownContainer"] code {
  background: #2A2552;
  color: #D9CFFF;
}

/* Captions, helper text, widget labels */
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stCaptionContainer"] span,
.stApp [data-testid="stCaptionContainer"] div {
  color: #A7ADC9 !important;
}

.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label,
.stApp label {
  color: #D6D9EE !important;
}

.stApp .metric-value,
.stApp .section-title,
.stApp .context-title,
.stApp .detail-value,
.stApp .chunk-file,
.stApp .citation-file,
.stApp .chat-empty strong,
.stApp .empty-state strong {
  color: #ECEDF9;
}

.stApp .metric-label,
.stApp .section-caption,
.stApp .detail-label,
.stApp .chunk-text,
.stApp .chunk-page,
.stApp .citation-meta,
.stApp .empty-state,
.stApp .chat-empty {
  color: #B4BAD5;
}

.stApp .metric-card {
  border-color: rgba(255, 255, 255, 0.06);
}

.stApp .metric-card.purple { background: linear-gradient(135deg, #241F44, #2C2552); }
.stApp .metric-card.blue { background: linear-gradient(135deg, #1B2742, #1F2E4E); }
.stApp .metric-card.mint { background: linear-gradient(135deg, #162F2A, #17352E); }
.stApp .metric-card.violet { background: linear-gradient(135deg, #241F46, #2A2250); }

.stApp .metric-icon {
  background: rgba(255, 255, 255, 0.08);
}

.stApp .metric-badge {
  background: rgba(53, 211, 153, 0.18);
  color: #7BEBC0;
}

.stApp .st-key-chat_panel,
.stApp .st-key-context_panel,
.stApp .st-key-dashboard_panel,
.stApp .st-key-dashboard-top {
  background: #181A30;
  border-color: var(--line);
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.28);
}

/* Tabs */
.stApp .stTabs [data-baseweb="tab-list"] {
  border-bottom-color: #2B2E4A;
}

.stApp .stTabs [data-baseweb="tab"] {
  color: #A7ADC9 !important;
}

.stApp .stTabs [aria-selected="true"] {
  color: #C4B5FF !important;
}

.stApp .stTabs [data-baseweb="tab-highlight"] {
  background-color: #A98BFF;
}

/* Empty states */
.stApp .chat-empty,
.stApp .empty-state {
  background: #1B1D35;
  border-color: #33375A;
}

/* Chat messages */
.stApp .user-bubble {
  background: linear-gradient(135deg, #2C2558, #342C66);
  border-color: #443B7C;
  color: #ECEDF9;
}

.stApp [class*="st-key-assistant_bubble_"] {
  background: #1E2038;
  border-color: #2E3150;
}

.stApp [class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"],
.stApp [class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"] p,
.stApp [class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"] ul,
.stApp [class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"] ol,
.stApp [class*="st-key-assistant_bubble_"] [data-testid="stMarkdownContainer"] li {
  color: #E4E6F4;
}

.stApp .user-avatar {
  background: #2E2A57;
  color: #B4A2FF;
}

.stApp .sources-row {
  border-top-color: #2B2E4A;
}

.stApp .sources-label {
  color: #A7ADC9;
}

.stApp .source-chip {
  background: #282352;
  border-color: #3B3370;
  color: #C4B5FF;
}

.stApp .chunk-card,
.stApp .citation-card {
  background: #1E2038;
  border-color: #2E3150;
}

.stApp .chunk-num,
.stApp .citation-label,
.stApp .k-pill,
.stApp .source-chip + span {
  background: #2A2552;
  color: #C4B5FF;
}

.stApp .chunk-score {
  background: rgba(53, 211, 153, 0.18);
  color: #7BEBC0;
}

.stApp .msg-time {
  color: #9CA2C2;
}

/* Expanders */
.stApp [data-testid="stExpander"] {
  background: #1B1D35;
  border-color: #2E3150;
}

.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary *,
.stApp [data-testid="stExpander"] details {
  background: transparent;
  color: #E4E6F4 !important;
}

/* Inputs, selects, sliders */
.stApp [data-testid="stTextInputRootElement"],
.stApp .stSelectbox [data-baseweb="select"] > div {
  background: #1B1D35 !important;
  border-color: #313455 !important;
  color: #ECEDF9 !important;
}

.stApp [data-testid="stTextInputField"],
.stApp [data-testid="stTextInputField"]::placeholder {
  color: #ECEDF9 !important;
}

.stApp [data-testid="stTextInputField"]::placeholder {
  color: #9AA0BC !important;
}

.stApp .stSelectbox [data-baseweb="select"] span,
.stApp .stSelectbox [data-baseweb="select"] div,
.stApp .stSelectbox [data-baseweb="select"] input {
  color: #ECEDF9 !important;
}

[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"] {
  background-color: #1B1D35;
  color: #ECEDF9;
}

[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"] {
  background-color: #2A2552;
  color: #FFFFFF;
}

.stApp [data-testid="stSlider"] [data-testid="stTickBarMin"],
.stApp [data-testid="stSlider"] [data-testid="stTickBarMax"],
.stApp [data-testid="stSlider"] [data-testid="stThumbValue"],
.stApp [data-testid="stSlider"] [data-testid="stTickBar"] * {
  color: #C9CDE6 !important;
}

/* File uploader */
.stApp [data-testid="stFileUploaderDropzone"] {
  background: #1B1D35;
  border-color: #443B7C;
}

.stApp [data-testid="stFileUploaderDropzone"] * {
  color: #C9CDE6 !important;
}

.stApp [data-testid="stFileUploaderDropzone"] button {
  background: #232644 !important;
  border: 1px solid #3A3E63 !important;
  color: #E4E6F4 !important;
}

/* Secondary buttons in the main area */
.stApp .stButton button[kind="secondary"],
.stApp .stButton button[data-testid="stBaseButton-secondary"] {
  background: #232644;
  border: 1px solid #3A3E63;
  color: #E4E6F4;
}

.stApp .stButton button[kind="secondary"]:hover,
.stApp .stButton button[data-testid="stBaseButton-secondary"]:hover {
  background: #2D3156;
  border-color: #4A4F7A;
  color: #FFFFFF;
}

/* Alerts stay light with dark text so messages are easy to read */
.stApp [data-testid="stAlertContainer"] p,
.stApp [data-testid="stAlertContainer"] span,
.stApp [data-testid="stAlertContainer"] div,
.stApp [data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"] {
  color: #1B1F3B !important;
}

/* Data tables keep a light canvas with dark text */
.stApp [data-testid="stDataFrame"] {
  background: #FFFFFF;
  border-radius: 10px;
}

/* Sidebar labels and counts */
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: #E8E3FF !important;
}

section[data-testid="stSidebar"] .brand-text {
  color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .corpus-title,
 section[data-testid="stSidebar"] .corpus-subtitle,
 section[data-testid="stSidebar"] .corpus-progress-label {
  color: #F1EDFF !important;
}

/* Header buttons */
.stApp .st-key-header_source button,
.stApp .st-key-header_theme button {
  background: #1B1D35 !important;
  border-color: #2B2E4A !important;
  color: #D6D9EE !important;
}

.stApp .st-key-header_source button:hover,
.stApp .st-key-header_theme button:hover {
  background: #2A2552 !important;
  border-color: #443B7C !important;
  color: #FFFFFF !important;
}

.stApp .st-key-header_docs button {
  background: #2A2452 !important;
  border-color: #443B7C !important;
  color: #C4B5FF !important;
}

.stApp .st-key-header_docs button:hover {
  background: #352C66 !important;
  border-color: #5A4A9A !important;
  color: #FFFFFF !important;
}
"""


@st.cache_resource(show_spinner="Loading models and local stores...")
def get_context() -> AppContext:
    settings: Settings = load_settings()
    return build_context(settings, Paths())


def _one_line(markup: str) -> str:
    return "".join(part.strip() for part in markup.strip().splitlines())


def get_session_id(ctx: AppContext) -> str:
    """Return the Mongo session id for this app visit; create it on first use."""
    sid = st.session_state.get("session_id")
    if not sid:
        sid = new_session_id()
        st.session_state["session_id"] = sid
    ctx.storage.start_session(str(sid))
    return str(sid)


def is_dark_theme() -> bool:
    return st.session_state.get("ui_theme", "light") == "dark"


def inject_theme() -> None:
    css = APP_CSS + (DARK_CSS if is_dark_theme() else "")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar(active: str, ctx: AppContext) -> None:
    docs = ctx.registry.list_documents()
    n_docs = len(docs)
    percent = min(100, max(0, n_docs))
    with st.sidebar:
        st.markdown(
            _one_line(
                f"""
                <div class="sidebar-brand">
                  <div class="brand-mark">{LAYERS_SVG}</div>
                  <div class="brand-text">RAG Answer<br/>Quality Lab</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        if st.button(
            "Chat (RAG QA)",
            key="nav_chat",
            type="primary" if active == "chat" else "secondary",
            icon=":material/chat_bubble:",
            width="stretch",
        ):
            st.session_state["nav_page"] = "chat"
            st.rerun()
        if st.button(
            "Evaluate",
            key="nav_dashboard",
            type="primary" if active == "dashboard" else "secondary",
            icon=":material/monitoring:",
            width="stretch",
        ):
            st.session_state["nav_page"] = "dashboard"
            st.rerun()
        st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)
        check = "✓" if n_docs else "–"
        st.markdown(
            _one_line(
                f"""
                <div class="corpus-card">
                  <div class="corpus-top">
                    <div class="corpus-icon">{DOC_SVG}</div>
                    <div class="corpus-title-row">
                      <div class="corpus-title">Document Corpus</div>
                      <span class="corpus-check">{check}</span>
                    </div>
                  </div>
                  <div class="corpus-subtitle">{n_docs} documents indexed</div>
                  <div class="corpus-progress-label">{n_docs} / 100 docs</div>
                  <div class="corpus-progress"><div style="width:{percent}%"></div></div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )


def project_source_url() -> str:
    """Return the project source link: env URL, git origin, or the local folder."""
    env_url = os.environ.get("PROJECT_SOURCE_URL", "").strip()
    if env_url:
        return env_url
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        remote = result.stdout.strip()
        if result.returncode == 0 and remote:
            if remote.startswith("git@") and ":" in remote:
                host, path = remote[4:].split(":", 1)
                remote = f"https://{host}/{path}"
            if remote.endswith(".git"):
                remote = remote[:-4]
            return remote
    except (OSError, subprocess.SubprocessError):
        pass
    return ROOT.as_uri()


def render_header(title: str, subtitle: str) -> None:
    left, right = st.columns([7.2, 2.8], gap="medium", vertical_alignment="center")
    with left:
        st.markdown(
            _one_line(
                f"""
                <div class="app-header">
                  <div>
                    <h1>{html.escape(title)}</h1>
                    <p>{html.escape(subtitle)}</p>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with right:
        docs_col, source_col, theme_col = st.columns(
            [2.4, 1, 1], gap="small", vertical_alignment="center"
        )
        with docs_col:
            if st.button(
                "View Docs",
                key="header_docs",
                icon=":material/article:",
                width="stretch",
                help="Open the ingested documents list",
            ):
                st.session_state["nav_page"] = "chat"
                st.session_state["chat_tabs"] = "Configuration"
                st.session_state["open_docs_view"] = True
                st.rerun()
        with source_col:
            source_url = project_source_url()
            st.link_button(
                " ",
                source_url,
                key="header_source",
                icon=":material/code:",
                help=f"Open project source: {source_url}",
            )
        with theme_col:
            dark = is_dark_theme()
            if st.button(
                " ",
                key="header_theme",
                icon=":material/light_mode:" if dark else ":material/dark_mode:",
                help="Switch to light theme" if dark else "Switch to dark theme",
            ):
                st.session_state["ui_theme"] = "light" if dark else "dark"
                st.rerun()


def render_metric_cards(cards: list[dict[str, str]]) -> None:
    parts = ['<div class="metric-grid">']
    for card in cards:
        badge = (
            f'<span class="metric-badge">{html.escape(card["badge"])}</span>'
            if card.get("badge")
            else ""
        )
        parts.append(
            _one_line(
                f"""
                <div class="metric-card {html.escape(card.get('tone', 'purple'))}">
                  <div class="metric-icon">{card.get('icon', DOC_SVG)}</div>
                  <div class="metric-body">
                    <div class="metric-value">{html.escape(card['value'])}</div>
                    <div class="metric-label">{html.escape(card['label'])}</div>
                  </div>
                  {badge}
                </div>
                """
            )
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def latest_eval_metrics(ctx: AppContext) -> tuple[int, float | None, float | None]:
    questions = 0
    try:
        files = sorted(ctx.paths.evaluation_dir.glob("dataset_*.json"))
        if files:
            data = json.loads(files[-1].read_text(encoding="utf-8"))
            raw_questions = data.get("questions", []) if isinstance(data, dict) else data
            questions = len(raw_questions) if isinstance(raw_questions, list) else 0
    except (OSError, json.JSONDecodeError):
        questions = 0
    hit: float | None = None
    faith: float | None = None
    runs = load_runs(str(ctx.paths.results))
    if runs:
        summary = runs[0].get("summary")
        if isinstance(summary, dict):
            doc_hit = (summary.get("hit_rate") or {}).get("doc", {})
            hit = doc_hit.get("5") if isinstance(doc_hit, dict) else None
            faith_block = summary.get("faithfulness") or {}
            faith = faith_block.get("mean") if isinstance(faith_block, dict) else None
    return questions, hit, faith


def chat_metric_cards(ctx: AppContext) -> list[dict[str, str]]:
    n_docs = len(ctx.registry.list_documents())
    questions, hit, faith = latest_eval_metrics(ctx)
    hit_text = f"{float(hit):.1f}%" if isinstance(hit, int | float) else "—"
    faith_text = f"{float(faith):.2f}" if isinstance(faith, int | float) else "—"
    return [
        {
            "value": str(n_docs),
            "label": "Documents",
            "tone": "purple",
            "icon": DOC_SVG,
            "badge": "Indexed" if n_docs else "Empty",
        },
        {
            "value": str(questions),
            "label": "Evaluation Questions",
            "tone": "blue",
            "icon": CHAT_SVG,
        },
        {
            "value": hit_text,
            "label": "Retrieval Hit-Rate@5",
            "tone": "mint",
            "icon": TARGET_SVG,
        },
        {
            "value": faith_text,
            "label": "Answer Faithfulness",
            "tone": "violet",
            "icon": SHIELD_SVG,
        },
    ]


def render_user_message(question: str, time_text: str = "") -> None:
    stamp = f'<span class="msg-time">{html.escape(time_text)}</span>' if time_text else ""
    st.markdown(
        _one_line(
            f"""
            <div class="chat-row user">
              <div class="user-bubble">
                <div>{html.escape(question)}</div>
                {stamp}
              </div>
              <div class="avatar user-avatar">{USER_SVG}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_assistant_message(answer: Answer, idx: int) -> None:
    left, right = st.columns([1, 16], gap="small", vertical_alignment="top")
    with left:
        st.markdown(
            f'<div class="avatar bot-avatar">{LAYERS_SVG}</div>',
            unsafe_allow_html=True,
        )
    with right:
        with st.container(key=f"assistant_bubble_{idx}"):
            st.markdown(answer.text)
            if answer.invalid_citations:
                st.warning(
                    "Citations removed because they reference labels not in the context: "
                    + ", ".join(answer.invalid_citations)
                )
            if answer.citations:
                chips = "".join(
                    f'<span class="source-chip">▤ {html.escape(c.filename)}'
                    + (
                        f" <span style='opacity:.65'>p.{c.page}</span>"
                        if c.page is not None
                        else ""
                    )
                    + "</span>"
                    for c in answer.citations
                )
                st.markdown(
                    '<div class="sources-row">'
                    f'<span class="sources-label">Sources ({len(answer.citations)})</span>'
                    f"{chips}</div>",
                    unsafe_allow_html=True,
                )


def strategy_label(strategy: str) -> str:
    return {
        "hybrid": "Hybrid (Dense + BM25)",
        "dense": "Dense",
        "bm25": "BM25",
    }.get(strategy, strategy.title())


def retrieval_context_html(answer: Answer, strategy: str, top_k: int) -> str:
    chunks = answer.retrieved[:top_k]
    title = f"Top-{len(chunks)} Retrieved Chunks ({strategy_label(strategy)} Search)"
    cards = []
    for item in chunks:
        page = f"p.{item.chunk.page}" if item.chunk.page is not None else "p.-"
        snippet = html.escape(item.chunk.text[:260].strip())
        cards.append(
            _one_line(
                f"""
                <div class="chunk-card">
                  <div class="chunk-num">{item.rank}</div>
                  <div class="chunk-body">
                    <div class="chunk-top">
                      <div class="chunk-file">{html.escape(item.chunk.filename)}
                        <span class="chunk-page">{html.escape(page)}</span>
                      </div>
                      <span class="chunk-score">{item.score:.2f}</span>
                    </div>
                    <div class="chunk-text">{snippet}</div>
                  </div>
                </div>
                """
            )
        )
    return (
        '<div class="context-header">'
        f'<div class="context-title">{html.escape(title)}</div>'
        f'<span class="k-pill">k = {top_k}</span>'
        "</div>"
        f'<div class="chunk-scroll">{"".join(cards)}</div>'
    )


def retrieval_details_html(
    answer: Answer,
    cfg: dict[str, Any],
    settings: Settings,
) -> str:
    strategy = str(cfg.get("strategy", "dense"))
    top_k = cfg.get("top_k", 5)
    chunk_size = cfg.get("chunk_size", 500)
    embedding_model = str(cfg.get("embedding_model", settings.embedding_model))
    embedder_name = embedding_model.rstrip("/").split("/")[-1]
    retrieval_ms = float(answer.timings.get("retrieval", 0.0)) * 1000.0
    total_s = float(answer.timings.get("total", 0.0))
    items = [
        ("Retrieval Method", strategy_label(strategy)),
        ("Top-k", str(top_k)),
        ("Chunk Size", f"{chunk_size} tokens"),
        ("Embedding Model", embedder_name),
        ("Retrieved in", f"{retrieval_ms:.0f} ms"),
        ("Total Latency", f"{total_s:.2f} s"),
    ]
    body = "".join(
        '<div><div class="detail-label">'
        f"{html.escape(label)}</div>"
        f'<div class="detail-value">{html.escape(value)}</div></div>'
        for label, value in items
    )
    return f'<div class="details-grid">{body}</div>'


def citations_html(answer: Answer) -> str:
    if not answer.citations:
        return (
            '<div class="empty-state"><strong>No citations</strong>'
            "The answer has no linked sources.</div>"
        )
    cards = []
    for c in answer.citations:
        page = f"p.{c.page}" if c.page is not None else "p.-"
        cards.append(
            _one_line(
                f"""
                <div class="citation-card">
                  <span class="citation-label">[{html.escape(c.label)}]</span>
                  <span class="citation-file">{html.escape(c.filename)}</span>
                  <span class="citation-meta">{html.escape(page)}<br/>{html.escape(c.chunk_id)}</span>
                </div>
                """
            )
        )
    return "".join(cards)


def metadata_html(
    answer: Answer,
    cfg: dict[str, Any],
    settings: Settings,
) -> str:
    tokens = answer.tokens
    items = [
        ("LLM Provider", settings.llm_provider),
        ("LLM Model", settings.llm_model),
        ("Judge Provider", settings.judge_provider),
        ("Judge Model", settings.judge_model),
        ("Top-k", str(cfg.get("top_k", 5))),
        ("Strategy", str(cfg.get("strategy", "dense"))),
        ("Generation Tokens", str(tokens.get("gen_prompt") or "—")),
        ("Completion Tokens", str(tokens.get("gen_completion") or "—")),
        ("Config Hash", answer.config_hash[:10] or "—"),
    ]
    body = "".join(
        '<div><div class="detail-label">'
        f"{html.escape(label)}</div>"
        f'<div class="detail-value">{html.escape(value)}</div></div>'
        for label, value in items
    )
    return f'<div class="details-grid">{body}</div>'


def render_answer(answer: Answer) -> None:
    """Backward-compatible wrapper used by simple page checks."""
    render_assistant_message(answer, 0)


@st.cache_data(ttl=15, show_spinner=False)
def load_runs(results_dir: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    root = Path(results_dir)
    if not root.is_dir():
        return rows
    for run_dir in sorted(root.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        summary_path = run_dir / "summary.json"
        config_path = run_dir / "config.json"
        metadata_path = run_dir / "metadata.json"
        if not (summary_path.exists() and config_path.exists() and metadata_path.exists()):
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows.append(
            {
                "run_id": run_dir.name,
                "name": config.get("name"),
                "strategy": config.get("strategy"),
                "top_k": config.get("top_k"),
                "chunk_size": config.get("chunk_size"),
                "experiment": metadata.get("experiment") or "-",
                "hit_doc@5": (summary.get("hit_rate") or {}).get("doc", {}).get("5"),
                "hit_chunk@5": (summary.get("hit_rate") or {}).get("chunk", {}).get("5"),
                "faithfulness": (summary.get("faithfulness") or {}).get("mean"),
                "n_questions": summary.get("n_questions"),
                "n_errors": summary.get("n_errors"),
                "summary": summary,
                "config": config,
                "metadata": metadata,
                "path": str(run_dir),
            }
        )
    return rows

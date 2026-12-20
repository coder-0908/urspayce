"""Headless Streamlit page smoke tests via streamlit.testing.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]

OFFLINE_ENV = {
    "EMBEDDING_MODEL": "hash",
    "LLM_PROVIDER": "fake",
    "LLM_MODEL": "fake-model",
    "JUDGE_PROVIDER": "fake",
    "JUDGE_MODEL": "fake-model",
    "LLM_CACHE_ENABLED": "false",
    "MONGODB_URI": "mongomock://local",
    "MONGODB_DB": "urspayce_test",
}


def _set_env(monkeypatch) -> None:
    for key, value in OFFLINE_ENV.items():
        monkeypatch.setenv(key, value)


def test_chatbot_page_renders(monkeypatch) -> None:
    _set_env(monkeypatch)
    at = AppTest.from_file(str(ROOT / "app" / "chatbot.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception


def test_dashboard_page_renders(monkeypatch) -> None:
    _set_env(monkeypatch)
    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception


def test_header_actions(monkeypatch) -> None:
    _set_env(monkeypatch)
    at = AppTest.from_file(str(ROOT / "app" / "chatbot.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    session_id = at.session_state["session_id"]
    assert isinstance(session_id, str) and len(session_id) == 32

    # View Docs opens the Configuration tab with the ingested document list.
    at.button(key="header_docs").click().run()
    assert not at.exception, at.exception
    assert at.session_state["nav_page"] == "chat"
    assert at.session_state["chat_tabs"] == "Configuration"
    assert at.session_state["open_docs_view"] is True
    assert at.session_state["session_id"] == session_id

    # Project Source links to the GitHub repo if configured, else the local folder.
    link = at.link_button(key="header_source")
    url = link.proto.url
    assert url.startswith("https://") or url.startswith("file://")
    assert url.endswith("urspayce") or "github.com" in url

    # Theme toggle switches light <-> dark and keeps the choice across reruns.
    at.button(key="header_theme").click().run()
    assert not at.exception, at.exception
    assert at.session_state["ui_theme"] == "dark"
    assert any("#0F1020" in m.value for m in at.markdown)
    at.run()
    assert at.session_state["ui_theme"] == "dark"
    at.button(key="header_theme").click().run()
    assert not at.exception, at.exception
    assert at.session_state["ui_theme"] == "light"
    assert not any("#0F1020" in m.value for m in at.markdown)

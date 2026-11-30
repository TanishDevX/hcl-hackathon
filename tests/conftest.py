"""Every test runs offline."""
import pytest

from report_comparator import config, llm


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test may call the real API; the scope check says yes unless a test overrides it."""
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(llm, "scope_json", lambda *_: llm.Scope(in_scope=True))

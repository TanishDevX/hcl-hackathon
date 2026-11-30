"""Tests: llm (fake LLM, no key or model needed)."""
import pytest

from report_comparator import config, llm


def test_rate_limited_model_falls_back_to_the_other(monkeypatch):
    class Limited(Exception):
        pass

    def create(model, *_):
        if model == config.GROQ_MODEL:
            raise Limited()
        return '{"found": false}'

    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(llm.groq, "RateLimitError", Limited)
    monkeypatch.setattr(llm, "_create", create)
    assert llm.answer_json("s", "u").found is False
    with pytest.raises(llm.LLMUnavailable, match="rate limit"):
        llm.metric_json("s", "u")

"""Tests: answer (fake LLM, no key or model needed)."""
import pytest

from helpers import hit
from report_comparator import config, llm
from report_comparator.pipeline import answer as answer_module
from report_comparator.pipeline import extract_metrics
from report_comparator.verification import verify


def reply(found=True, text="Revenue was ₹2,67,021 crore.", quote="Revenue from operations 12 2,67,021", source=1):
    return lambda *_: llm.Answer(found=found, answer=text, citations=[{"source": source, "quote": quote}])


@pytest.fixture
def fake_search(monkeypatch):
    monkeypatch.setattr(answer_module, "retrieve", lambda *a, **k: [hit()])


def test_answered_with_page_citation(fake_search):
    out = answer_module.answer("What was TCS revenue?", complete=reply())
    assert out["status"] == "answered"
    assert (out["citations"][0]["company"], out["citations"][0]["page"]) == ("TCS", 167)


@pytest.mark.parametrize("complete", [
    reply(found=False),
    reply(quote="Revenue from operations 12 3,00,000"),
    reply(text="Revenue was ₹3,00,000 crore."),
    reply(source=4),
    reply(text=""),
])
def test_any_failed_gate_refuses(fake_search, complete):
    out = answer_module.answer("What was TCS revenue?", complete=complete)
    assert (out["status"], out["answer"], out["citations"]) == ("not_found", verify.NOT_FOUND, [])


def test_low_retrieval_score_never_calls_llm(monkeypatch):
    monkeypatch.setattr(answer_module, "retrieve", lambda *a, **k: [hit(cos=0.01)])

    def boom(*_):
        raise AssertionError("LLM must not be called")

    assert answer_module.answer("weather on Mars?", complete=boom)["status"] == "not_found"


def test_llm_failure_is_not_reported_as_not_found(fake_search):
    def down(*_):
        raise llm.LLMUnavailable("no key")

    assert answer_module.answer("What was TCS revenue?", complete=down)["status"] == "unavailable"


def test_company_detection():
    assert answer_module.detect_companies("HCL Tech vs Infy") == ["HCLTech", "Infosys"]
    assert answer_module.detect_companies("What about Wipro?") == []


def test_off_topic_stops_before_search(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not search or answer")

    monkeypatch.setattr(answer_module, "retrieve", boom)
    out = answer_module.answer("What is the weather today?", complete=boom,
                               classify=lambda *_: llm.Scope(in_scope=False))
    assert (out["status"], out["answer"], out["searched"], out["retrieved"]) == ("not_found", verify.NOT_FOUND, False, [])


def test_question_about_the_tool_is_answered_without_search(monkeypatch):
    monkeypatch.setattr(answer_module, "retrieve", lambda *a, **k: pytest.fail("searched"))
    out = answer_module.answer("which three company we are anylysing",
                               classify=lambda *_: llm.Scope(in_scope=True, about_tool=True))
    assert (out["status"], out["citations"], out["searched"]) == ("answered", [], False)
    assert all(company in out["answer"] for company in config.COMPANIES)


def test_comparison_uses_the_chart_figures(monkeypatch):
    rows = {(c, "profit"): dict(company=c, status="verified", value_as_printed=v, raw_value=float(v.replace(",", "")),
                                raw_unit="crore", report="r", file="f", page=1, quote="q")
            for c, v in (("TCS", "49,454"), ("HCLTech", "16,652"), ("Infosys", "29,474"))}
    monkeypatch.setattr(extract_metrics, "load_raw", lambda: rows)
    out = answer_module.answer("compare these companies on net profit")
    assert "TCS ₹49,454 crore" in out["answer"] and "Highest: TCS; lowest: HCLTech" in out["answer"]
    assert len(out["citations"]) == 3
    for narrower in ("compare net profit growth", "compare net profit with 2024-25", "TCS net profit",
                     "which company has the best AI strategy for profit"):
        assert answer_module.comparison_from_chart(narrower) is None


def test_failed_scope_check_does_not_search(monkeypatch):
    def down(*_):
        raise llm.LLMUnavailable("no key")

    monkeypatch.setattr(answer_module, "retrieve", lambda *a, **k: pytest.fail("searched"))
    assert answer_module.answer("revenue?", classify=down)["status"] == "unavailable"


def test_bad_quote_is_retried_without_that_page(monkeypatch):
    monkeypatch.setattr(answer_module, "retrieve",
                        lambda *a, **k: [hit("A summary page with other words.", page=36), hit()])
    replies = iter([reply()(), reply()()])       # source 1 both times: wrong page first, right page second
    out = answer_module.answer("What was TCS revenue?", complete=lambda *_: next(replies))
    assert out["status"] == "answered" and out["citations"][0]["page"] == 167


def test_chart_page_is_moved_to_the_front(monkeypatch):
    monkeypatch.setattr(extract_metrics, "load_raw", lambda: {("Infosys", "headcount"): {"status": "verified", "page": 144}})
    pages = [hit(company="Infosys", page=p) for p in (271, 324, 144)]
    monkeypatch.setattr(answer_module, "search", lambda q, c, k, mode: pages[:k])
    assert [h.page for h in answer_module.retrieve("How many employees did Infosys have?")] == [144, 271, 324]
    assert [h.page for h in answer_module.retrieve("What are Infosys's risks?")] == [271, 324, 144]
    # a verified page the search missed is still added
    monkeypatch.setattr(answer_module, "search", lambda q, c, k, mode: pages[:2])
    monkeypatch.setattr(answer_module, "page_hit", lambda c, p: hit(company=c, page=p))
    assert [h.page for h in answer_module.retrieve("How many employees did Infosys have?")] == [144, 271, 324]

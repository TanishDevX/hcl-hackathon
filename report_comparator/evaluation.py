"""Evaluation against eval/gold.jsonl.

  python -m report_comparator.evaluation          retrieval and first-gate numbers (no key needed)
  python -m report_comparator.evaluation --llm    full answers: refusals, citation pages, expected figures, chart figures
  python -m report_comparator.evaluation --llm q01 q21   only those questions (a full run uses a lot of free-tier quota)
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd

from report_comparator import config, llm
from report_comparator.pipeline import extract_metrics
from report_comparator.pipeline.answer import answer, retrieve
from report_comparator.verification import verify

RESULTS = config.ROOT / "eval" / "results"
# Gold question ids whose expected number is also the expected chart figure.
CHART_GOLD = {("TCS", "revenue"): "q01", ("TCS", "headcount"): "q02", ("TCS", "attrition"): "q03",
              ("Infosys", "revenue"): "q05", ("Infosys", "headcount"): "q06", ("Infosys", "attrition"): "q07",
              ("HCLTech", "revenue"): "q09", ("HCLTech", "headcount"): "q10", ("HCLTech", "attrition"): "q11"}


def load_gold() -> list[dict]:
    with (config.ROOT / "eval" / "gold.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_set(item: dict) -> set:
    return {(g["company"], g["pdf_page"]) for g in item["gold_pages"]}


def table(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns)
    return head + "".join("\n| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False))


def retrieval_report(gold: list[dict]) -> str:
    answerable = [g for g in gold if not g["should_refuse"]]
    rows = []
    for mode in ("bm25", "vector", "hybrid"):
        hit_count, reciprocal = 0, 0.0
        for item in answerable:
            ranked = [(h.company, h.page) for h in retrieve(item["question"], mode=mode, pin=False)]
            ranks = [i for i, key in enumerate(ranked, 1) if key in gold_set(item)]
            hit_count += bool(ranks)
            reciprocal += 1 / ranks[0] if ranks else 0
        rows.append({"mode": mode, "questions": len(answerable),
                     "gold page retrieved": f"{hit_count}/{len(answerable)}",
                     "MRR": round(reciprocal / len(answerable), 3)})

    scores = []
    for item in gold:
        passed, best = verify.retrieval_gate(retrieve(item["question"]))
        scores.append({"id": item["id"], "refuse": item["should_refuse"], "score": round(best, 3), "passed": passed})
    s = pd.DataFrame(scores)
    missed = [item["id"] for item in answerable
              if not gold_set(item) & {(h.company, h.page) for h in retrieve(item["question"])}]
    return "\n".join([
        "## Retrieval", "", table(pd.DataFrame(rows)), "",
        f"Questions with no gold page in the hybrid results: {', '.join(missed) or 'none'}", "",
        "## Gate 1 (retrieval score)", "",
        f"- threshold: {config.MIN_SCORE}",
        f"- answerable: lowest score {s[~s.refuse].score.min()}, wrongly blocked "
        f"{(~s[~s.refuse].passed).sum()}/{(~s.refuse).sum()}",
        f"- unanswerable: highest score {s[s.refuse].score.max()}, blocked by this gate "
        f"{(~s[s.refuse].passed).sum()}/{s.refuse.sum()} (the rest rely on the LLM and quote gates)",
    ])


def answer_report(gold: list[dict]) -> str:
    wanted = {a for a in sys.argv[1:] if not a.startswith("-")}
    asked = [g for g in gold if not wanted or g["id"] in wanted]
    rows = []
    for item in asked:
        started = time.time()
        out = answer(item["question"])
        cited = {(c["company"], c["page"]) for c in out["citations"]}
        found = verify.numbers(out["answer"])
        expected = item["expected_numbers"]
        rows.append({
            "id": item["id"], "type": item["type"], "should_refuse": item["should_refuse"],
            "status": out["status"], "citation_on_gold_page": bool(cited & gold_set(item)),
            "expected_numbers_found": all(float(n) in found for n in expected) if expected else "",
            "seconds": round(time.time() - started, 1), "answer": out["answer"], "reason": out["reason"],
            "cited": "; ".join(f"{c} p.{p}" for c, p in sorted(cited)),
        })
        print(f"  {item['id']} {out['status']:11} {out['reason'][:80]}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "per_question.csv", index=False)

    ran = df[df.status != "unavailable"]
    refuse, ask = ran[ran.should_refuse], ran[~ran.should_refuse]
    answered = ask[ask.status == "answered"]
    numeric = ask[ask.expected_numbers_found != ""]

    chart = {(r["company"], r["metric"]): r for r in extract_metrics.run()}
    expected = {g["id"]: g["expected_numbers"] for g in gold}
    chart_rows = []
    for key, gold_id in CHART_GOLD.items():
        r = chart[key]
        got = r.get("raw_value")
        chart_rows.append({"company": key[0], "metric": key[1], "status": r["status"], "value": got or "",
                           "gold": (expected[gold_id] or [""])[0], "page": r.get("page", ""),
                           "match": got in [float(n) for n in expected[gold_id]]})
    return "\n".join([
        "## Answers", "",
        f"- model: {config.GROQ_MODEL}",
        f"- questions run: {len(ran)}/{len(df)} (the others could not reach the LLM)",
        f"- unanswerable correctly refused: {(refuse.status == 'not_found').sum()}/{len(refuse)}",
        f"- answerable answered: {len(answered)}/{len(ask)}",
        f"- answered with at least one citation on a gold page: {answered.citation_on_gold_page.sum()}/{len(answered)}",
        f"- numeric questions with every expected number: {(numeric.expected_numbers_found == True).sum()}/{len(numeric)}",
        "", "## Chart figures", "", table(pd.DataFrame(chart_rows)),
    ])


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    gold = load_gold()
    parts = ["# Evaluation", "", f"{len(gold)} questions in eval/gold.jsonl.", "", retrieval_report(gold)]
    if "--llm" in sys.argv:
        if not llm.configured():
            sys.exit("--llm needs GROQ_API_KEY in .env")
        parts += ["", answer_report(gold)]
    (RESULTS / "summary.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n".join(parts))

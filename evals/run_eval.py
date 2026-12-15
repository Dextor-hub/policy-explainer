"""Score the eligibility checker on evals/questions.jsonl.

  verdict accuracy   the verdict is one a person marked as right. Some
                     questions accept two ("cataract: yes, or unclear
                     because of the waiting period").
  clause accuracy    for answerable questions, one of the clauses shown is
                     the clause a person marked (or sits under it).
  refusals           questions the policy doesn't cover at all must come
                     back not_in_document. This is the one that matters
                     most: a confident "yes" here is how a bot misleads
                     a customer.
  confident yes      out-of-scope questions answered "yes". Should be 0.
  false refusals     answerable questions wrongly marked not_in_document.

Run:  python -m evals.run_eval [--engine claude]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from explainer.checker import check  # noqa: E402


def clause_hit(cited: list[str], gold: list[str]) -> bool:
    return any(c == g or c.startswith(g + ".") for c in cited for g in gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=None, help="offline or claude (default: claude if a key is set)")
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(HERE / "questions.jsonl", encoding="utf-8") if l.strip()]
    rows, t0 = [], time.time()
    for q in qs:
        r = check(q["question"], q["policy"], engine=args.engine)
        cited = ([r.covering_clause.clause_id] if r.covering_clause else []) + [e.clause_id for e in r.exclusions]
        row = {"id": q["id"], "policy": q["policy"], "question": q["question"], "verdict": r.verdict,
               "expected": q["verdicts"], "cited": cited, "engine": r.engine,
               "verdict_ok": r.verdict in q["verdicts"]}
        if q["gold_clauses"]:
            row["clause_ok"] = clause_hit(cited, q["gold_clauses"])
        rows.append(row)
        mark = "ok " if row["verdict_ok"] else "XX "
        print(f"{mark}{q['id']} {q['question'][:60]:<62} -> {r.verdict:<16} {', '.join(cited[:3])}")

    out_of_scope = [r for r in rows if r["expected"] == ["not_in_document"]]
    answerable = [r for r in rows if "not_in_document" not in r["expected"]]
    with_clause = [r for r in rows if "clause_ok" in r]
    by_policy = defaultdict(list)
    for r in rows:
        by_policy[r["policy"]].append(r["verdict_ok"])

    summary = {
        "engine": rows[0]["engine"],
        "questions": len(rows),
        "verdict_accuracy": sum(r["verdict_ok"] for r in rows) / len(rows),
        "clause_accuracy": sum(r["clause_ok"] for r in with_clause) / len(with_clause),
        "refusal_rate_out_of_scope": sum(r["verdict"] == "not_in_document" for r in out_of_scope) / len(out_of_scope),
        "confident_yes_out_of_scope": sum(r["verdict"] == "yes" for r in out_of_scope),
        "false_refusal_rate": sum(r["verdict"] == "not_in_document" for r in answerable) / len(answerable),
        "by_policy": {k: sum(v) / len(v) for k, v in by_policy.items()},
        "seconds_per_question": round((time.time() - t0) / len(rows), 2),
    }
    print()
    for k, v in summary.items():
        if isinstance(v, float) and k != "seconds_per_question":
            v = f"{v:.0%}"
        print(f"{k:<28}{v}")
    (HERE / f"results_{summary['engine']}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

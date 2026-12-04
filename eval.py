"""Evaluate run.py against a practice CSV.

Metrics: LLM-as-judge (CORRECT/PARTIAL/WRONG), exact match, token F1, source match.
Usage: python eval.py --csv qna.csv
"""
import argparse
import csv
import json
import re
from collections import Counter

import llm
import run


def find_column(columns, *keywords):
    for key in keywords:
        for c in columns:
            if key in c.lower():
                return c
    raise SystemExit(f"No column matching {keywords} in {columns}")


def tokens(text):
    return re.findall(r"\w+", str(text).lower())


def token_f1(pred, gold):
    p, g = Counter(tokens(pred)), Counter(tokens(gold))
    common = sum((p & g).values())
    if not common:
        return 0.0
    precision, recall = common / sum(p.values()), common / sum(g.values())
    return 2 * precision * recall / (precision + recall)


def source_set(source):
    return {re.sub(r"^(document|tool):\s*", "", s.strip().lower())
            for s in str(source).split("+") if s.strip()}


def judge(query, gold, pred):
    prompt = ("Grade the ANSWER against the EXPECTED answer. CORRECT = same facts and conclusion "
              "(extra true detail is fine). PARTIAL = right direction but missing or muddled key facts. "
              "WRONG = wrong or invented facts or conclusion.\n"
              f"QUERY: {query}\nEXPECTED: {gold}\nANSWER: {pred}\n"
              'Reply as JSON: {"verdict": "CORRECT|PARTIAL|WRONG", "why": "one sentence"}')
    r = llm.generate({"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
    try:
        parts = r["candidates"][0]["content"]["parts"]
        v = json.loads("".join(p.get("text", "") for p in parts))
        return v["verdict"].upper(), v.get("why", "")
    except (KeyError, IndexError, ValueError):
        return "UNJUDGED", "judge reply could not be read"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="qna.csv")
    args = parser.parse_args()
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("CSV has no rows")
    columns = list(rows[0])
    q_col = find_column(columns, "query", "question")
    a_col = find_column(columns, "expected", "answer")
    s_col = find_column(columns, "source")

    results = run.answer_all([r[q_col] for r in rows], "eval_answers.json")
    report = []
    for row, res in zip(rows, results):
        try:
            verdict, why = judge(row[q_col], row[a_col], res["answer"])
        except RuntimeError as e:
            verdict, why = "UNJUDGED", str(e)
        report.append({**res, "expected_answer": row[a_col], "expected_source": row[s_col],
                       "verdict": verdict, "why": why,
                       "exact": tokens(res["answer"]) == tokens(row[a_col]),
                       "f1": token_f1(res["answer"], row[a_col]),
                       "source_ok": source_set(res["source"]) == source_set(row[s_col])})

    n = len(report)
    summary = {"model": llm.MODEL, "queries": n,
               "judge": dict(Counter(r["verdict"] for r in report)),
               "exact_match": sum(r["exact"] for r in report) / n,
               "mean_token_f1": round(sum(r["f1"] for r in report) / n, 3),
               "source_match": f"{sum(r['source_ok'] for r in report)}/{n}"}
    with open("eval_report.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": report}, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))
    for r in report:
        if r["verdict"] != "CORRECT" or not r["source_ok"]:
            print(f"\nQ: {r['query']}\n  got: {r['answer']}\n  expected: {r['expected_answer']}"
                  f"\n  source: {r['source']} (expected {r['expected_source']})\n  {r['verdict']}: {r['why']}")


if __name__ == "__main__":
    main()

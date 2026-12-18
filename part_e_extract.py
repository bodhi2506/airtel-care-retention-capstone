"""Part E1, Tasks 2 and 3: extraction with retry and feedback, measured on 300 tickets.

Run: python part_e_extract.py
Writes outputs/extraction_tradeoff.csv, outputs/extraction_results.csv, outputs/prompt_cleaning.json
and outputs/extraction_quality.json.
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Call the model up to max_attempts times; return the outcome and every prompt sent."""
    feedback, prompts, reason = "", [], None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompts.append(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as e:
            reason = "parse"
            feedback = "Your previous response was invalid: %s. Reply with one JSON object only, no code fence." % e
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: %s." % "; ".join(problems)
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result, "prompts": prompts}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None, "prompts": prompts}


def load_sample():
    t = pd.read_csv("data/clean/tickets.csv", keep_default_na=False).sort_values("ticket_id").head(300)
    return t.reset_index(drop=True)


def main():
    os.makedirs("outputs", exist_ok=True)
    sample = load_sample()
    texts = [clean_for_prompt(x) for x in sample["text"]]

    before, after = int(sample["text"].str.len().sum()), sum(len(x) for x in texts)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100.0 * (before - after) / before, 2)}, f, indent=2)

    tradeoff, results_2 = [], None
    for max_attempts in (1, 2, 3):
        outcomes = [extract(tid, text, max_attempts) for tid, text in zip(sample["ticket_id"], texts)]
        calls = sum(o["attempts"] for o in outcomes)
        tradeoff.append({"max_attempts": max_attempts,
                         "accepted": sum(o["status"] == "accepted" for o in outcomes),
                         "rejected": sum(o["status"] == "rejected" for o in outcomes),
                         "mean_attempts": round(calls / len(outcomes), 4),
                         "prompt_chars": sum(len(p) for o in outcomes for p in o["prompts"])})
        if max_attempts == 2:
            results_2 = outcomes
    pd.DataFrame(tradeoff).to_csv("outputs/extraction_tradeoff.csv", index=False)

    rows = []
    for tid, o in zip(sample["ticket_id"], results_2):
        r = o["result"] or {}
        rows.append({"ticket_id": tid, "status": o["status"], "attempts": o["attempts"],
                     "failure_reason": o["failure_reason"], "issue_type": r.get("issue_type", ""),
                     "urgency": r.get("urgency", "")})
    results = pd.DataFrame(rows)
    results.to_csv("outputs/extraction_results.csv", index=False)

    accepted = results[results["status"] == "accepted"].merge(sample[["ticket_id", "category"]], on="ticket_id")
    agreement = (accepted["issue_type"] == accepted["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(len(accepted)), "issue_type_agreement": round(float(agreement), 4)}, f, indent=2)
    print(pd.DataFrame(tradeoff))
    print("agreement", round(float(agreement), 4))


if __name__ == "__main__":
    main()

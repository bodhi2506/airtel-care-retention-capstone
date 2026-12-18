"""Part E5: urgency-only and risk-aware queues of 25 tickets, compared by churn rate.

Run: python part_e_queue.py   (writes outputs/priority_queue.csv and outputs/queue_evaluation.json)
"""
import json
import os

import pandas as pd

URGENCY = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def churn_rate(queue, churned):
    subs = queue["subscriber_id"].drop_duplicates()
    return len(subs), float(churned.reindex(subs).mean())


def main():
    os.makedirs("outputs", exist_ok=True)
    results = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    churned = features.set_index("subscriber_id")["churned"]

    q = (results[results["status"] == "accepted"]
         .merge(tickets[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id")
         .merge(scores, on="subscriber_id"))
    q["u"], q["b"] = q["urgency"].map(URGENCY), q["risk_band"].map(BAND)
    urgency_only = q.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = q.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)
    base = float(features["churned"].mean())
    n_u, rate_u = churn_rate(urgency_only, churned)
    n_r, rate_r = churn_rate(risk_aware, churned)
    evaluation = {"base_churn_rate": round(base, 4), "urgency_only_distinct_subscribers": n_u,
                  "urgency_only_churn_rate": round(rate_u, 4), "risk_aware_distinct_subscribers": n_r,
                  "risk_aware_churn_rate": round(rate_r, 4), "risk_aware_lift": round(rate_r / base, 2),
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))
    print(risk_aware.head(3)[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]])


if __name__ == "__main__":
    main()

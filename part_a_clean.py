"""Part A, Tasks 3, 5 and 6: audit the raw subscribers, clean all three sources, measure imputation.

Run: python part_a_clean.py
Writes outputs/audit_report.csv, data/clean/{subscribers,tickets,monthly_usage}.csv,
outputs/rejected_rows.csv, outputs/clean_log.json and outputs/imputation_experiment.csv.
"""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import dedupe, fetch_all

RAW = "data/raw_subscribers.csv"
PLANS = "data/plans.csv"
MISSING = {"", "NA", "null", "None"}
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
            "signup_date_invalid"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def plan_ids():
    return set(pd.read_csv(PLANS, dtype=str)["plan_id"])


# ---------------------------------------------------------------- audit (Task 3)
def _missing(s):
    return s.str.strip().isin(MISSING)


def audit(raw, plans):
    num = lambda c: pd.to_numeric(raw[c].str.strip(), errors="coerce")
    tenure, charges, total = num("tenure_months"), num("monthly_charges_inr"), num("total_billed_inr")
    in_range = tenure.between(1, 72)
    positive = charges > 0
    comparable = in_range & positive
    no_exact = raw.drop_duplicates()
    plan = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(no_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(_missing(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(_missing(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(_missing(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(_missing(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~in_range).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~positive).sum())),
        ("billing_total_mismatch", int((comparable & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~_missing(raw["plan_id"]) & ~plan.isin(plans)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------------------------------------------------------------- cleaning steps (Task 5)
def step1_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def step2_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].where(~df[c].isin(MISSING), np.nan)
    return df


def step3_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def step4_dedupe(df):
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact = before - len(df)
    df["_pos"] = range(len(df))
    keep = (df.sort_values(["subscriber_id", "last_updated", "_pos"])
              .drop_duplicates("subscriber_id", keep="last"))
    stale = len(df) - len(keep)
    df = df.loc[sorted(keep.index)].drop(columns="_pos").reset_index(drop=True)
    return df, exact, stale


def step5_reject(df, plans):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans)
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing, "subscriber_id"], "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown, "subscriber_id"], "reason": "unknown_plan_id"}),
    ])
    return df[~missing & ~unknown].reset_index(drop=True), rejected


def step6_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def step7_impute(df):
    df = df.copy()
    for c in ["tenure_months", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
        df[c] = df[c].fillna(df[c].median())
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def step8_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing(df):
    df = df.copy()
    real = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = real & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def step10_write(df, path="data/clean/subscribers.csv"):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    df = df[OUT_COLS]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


def clean_subscribers(raw, plans):
    df = step3_normalise(step2_missing(step1_trim(raw)))
    df, exact, stale = step4_dedupe(df)
    df, rejected = step5_reject(df, plans)
    df = step9_billing(step8_dates(step7_impute(step6_numeric(df))))
    out = step10_write(df)
    log = {"exact_duplicates_dropped": exact, "stale_key_duplicates_dropped": stale,
           "rejected_subscribers": len(rejected),
           "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
           "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
           "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
           "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
           "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum())}
    return out, rejected, log


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- tickets and usage
def clean_tickets(subscriber_ids):
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    t = pd.DataFrame(dedupe(rows))
    orphan = ~t["subscriber_id"].isin(subscriber_ids)
    rejected = pd.DataFrame({"entity": "ticket", "record_id": t.loc[orphan, "ticket_id"], "reason": "orphan_subscriber"})
    t = t[~orphan].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    t = t.sort_values("ticket_id").reset_index(drop=True)
    t.to_csv("data/clean/tickets.csv", index=False)
    return t, rejected


def clean_usage(subscriber_ids):
    u = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan = ~u["subscriber_id"].isin(subscriber_ids)
    rejected = pd.DataFrame({"entity": "monthly_usage",
                             "record_id": u.loc[orphan, "subscriber_id"] + "|" + u.loc[orphan, "month"],
                             "reason": "orphan_subscriber"})
    u = u[~orphan].reset_index(drop=True)
    u.to_csv("data/clean/monthly_usage.csv", index=False)
    return u, rejected


# ---------------------------------------------------------------- imputation experiment (Task 6)
def imputation_experiment(clean):
    known = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(known)
    rng = random.Random(7)
    hidden = rng.sample(range(n), 200)
    mask = np.zeros(n, dtype=bool)
    mask[hidden] = True
    rest, test = known[~mask], known[mask]
    truth = test["monthly_charges_inr"].to_numpy()
    plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
    preds = {"global_mean": np.full(len(test), rest["monthly_charges_inr"].mean()),
             "global_median": np.full(len(test), rest["monthly_charges_inr"].median()),
             "plan_median": test["plan_id"].map(plan_med).to_numpy()}
    return pd.DataFrame([{"strategy": k, "mae_inr": round(float(np.mean(np.abs(v - truth))), 2)}
                         for k, v in preds.items()])


def main():
    os.makedirs("outputs", exist_ok=True)
    raw, plans = read_raw(), plan_ids()
    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False)

    clean, rej_subs, log = clean_subscribers(raw, plans)
    hash1 = sha256("data/clean/subscribers.csv")
    clean, rej_subs, log = clean_subscribers(read_raw(), plans)  # second full run: must be identical
    hash2 = sha256("data/clean/subscribers.csv")

    ids = set(clean["subscriber_id"])
    tickets, rej_tickets = clean_tickets(ids)
    usage, rej_usage = clean_usage(ids)
    pd.concat([rej_subs, rej_tickets, rej_usage]).to_csv("outputs/rejected_rows.csv", index=False)

    log.update({"subscribers_out": len(clean), "tickets_out": len(tickets), "usage_rows_out": len(usage),
                "rejected_tickets": len(rej_tickets), "rejected_usage_rows": len(rej_usage),
                "sha256_run1": hash1, "sha256_run2": hash2})
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    imputation_experiment(clean).to_csv("outputs/imputation_experiment.csv", index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()

"""Part A, Task 4: validate subscriber records against a fixed schema.

validate_record(record, schema) returns a list of (field, rule) pairs. Nothing is normalised:
a contract written "One-Year" is a violation.
Run: python schema_check.py   (needs data/clean/subscribers.csv; writes outputs/validation_report.csv)
"""
import csv
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def is_missing(value):
    return value is None or str(value).strip() in MISSING


def safe_int(value):
    """Return an int, or None when the value cannot be read as a whole number."""
    try:
        f = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if f != f or f != int(f):  # NaN or a fraction
        return None
    return int(f)


def safe_float(value):
    """Return a float, or None when the value cannot be read as a number."""
    try:
        f = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def validate_record(record, schema):
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if rules.get("required") and is_missing(value):
            problems.append((field, "required"))
            continue
        if is_missing(value):
            continue
        if rules["type"] == "int":
            value = safe_int(value)
        elif rules["type"] == "float":
            value = safe_float(value)
        if value is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def validate_frame(df, stage):
    counts, bad_rows = Counter(), 0
    for record in df.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        counts.update(problems)
        bad_rows += bool(problems)
    rows = [{"stage": stage, "field": f, "rule": r, "violations": n} for (f, r), n in sorted(counts.items())]
    rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": bad_rows})
    return rows


def main():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    clean = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    rows = validate_frame(raw, "raw") + validate_frame(clean, "clean")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/validation_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

"""Part B, Tasks 1 and 2: build data/care.db from schema.sql and the clean files, then prove the constraints.

Run: python build_db.py   (writes outputs/db_counts.csv and outputs/constraint_tests.csv)
"""
import csv
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def none_if_empty(v):
    return None if pd.isna(v) or v == "" else v


def load(con):
    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    agents = pd.read_csv("data/agents.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    con.executemany("INSERT INTO plans VALUES (?, ?, ?, ?, ?)", plans.itertuples(index=False, name=None))
    con.executemany(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr,"
        " support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r.subscriber_id, r.name, r.phone, r.city, r.plan_id, r.contract, int(r.tenure_months),
          float(r.monthly_charges_inr), int(r.support_calls_30d), 1 if r.autopay == "Yes" else 0,
          none_if_empty(r.signup_date), none_if_empty(r.cancellation_reason), int(r.retention_offer_declined),
          int(r.churned)) for r in subs.itertuples(index=False)])
    con.executemany("INSERT INTO agents VALUES (?, ?, ?, ?, ?)", agents.itertuples(index=False, name=None))
    con.executemany(
        "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r.ticket_id, r.subscriber_id, r.created_at, r.category, r.channel, r.priority, r.city, r.agent_id,
          None if r.resolution_hours == "" else float(r.resolution_hours), r.text) for r in tickets.itertuples(index=False)])
    con.executemany("INSERT INTO monthly_usage VALUES (?, ?, ?)", usage.itertuples(index=False, name=None))
    con.commit()


SUB_COLS = ("subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, "
            "support_calls_30d, autopay, retention_offer_declined, churned")


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0002'").fetchone()[0]
    attempts = [
        ("fk_unknown_plan", "INSERT INTO subscribers (%s) VALUES ('S9001', 'Test One', '8000000001', 'Delhi', 'P99', "
                            "'one-year', 12, 499, 0, 1, 0, 0)" % SUB_COLS, ()),
        ("pk_duplicate", "INSERT INTO subscribers (%s) VALUES ('S0001', 'Test Two', '8000000002', 'Delhi', 'P01', "
                         "'one-year', 12, 499, 0, 1, 0, 0)" % SUB_COLS, ()),
        ("unique_phone", "INSERT INTO subscribers (%s) VALUES ('S9003', 'Test Three', ?, 'Delhi', 'P01', "
                         "'one-year', 12, 499, 0, 1, 0, 0)" % SUB_COLS, (existing_phone,)),
        ("not_null_name", "INSERT INTO subscribers (%s) VALUES ('S9004', NULL, '8000000004', 'Delhi', 'P01', "
                          "'one-year', 12, 499, 0, 1, 0, 0)" % SUB_COLS, ()),
        ("fk_unknown_subscriber", "INSERT INTO tickets VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', "
                                  "'app', 'Low', 'Delhi', 'A01', 10.0, 'test')", ()),
    ]
    results = []
    for test, sql, params in attempts:
        try:
            con.execute(sql, params)
            results.append({"test": test, "raised": False, "message": "no error"})
        except sqlite3.IntegrityError as e:
            results.append({"test": test, "raised": True, "message": str(e)})
        con.rollback()
    con.execute(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
        "monthly_charges_inr, autopay, retention_offer_declined, churned) "
        "VALUES ('S9006', 'Test Six', '8000000006', 'Delhi', 'P01', 'one-year', 12, 499, 1, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9006'").fetchone()
    con.rollback()
    results.append({"test": "defaults", "raised": False, "message": "country=%s;support_calls_30d=%s" % (country, calls)})
    return results


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")
    load(con)
    counts = [{"table": t, "rows": con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]} for t in TABLES]
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)
    tests = constraint_tests(con)
    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["test", "raised", "message"])
        w.writeheader()
        w.writerows(tests)
    after = [con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0] for t in TABLES]
    assert after == [c["rows"] for c in counts], "a test insert was not rolled back"
    con.close()
    print(counts)
    for t in tests:
        print(t)


if __name__ == "__main__":
    main()

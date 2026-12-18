# Why the comparison allows 0.01 + 1e-9: SQLite's ROUND rounds a half away from zero, while pandas
# rounds a half to the even digit, so the two engines can differ by exactly 0.01 on a value that ends
# in 5 (q08, S1861: SQLite -15.63 against pandas -15.62). In floating point abs(-15.63 - -15.62) is
# 0.010000000000001563, so a literal "<= 0.01" would wrongly fail; 1e-9 absorbs that error.
"""Part B, Task 4: reconcile the SQL answers with pandas and DuckDB.

Run after python run_queries.py:  python part_b_reconcile.py
Writes outputs/subscriber_features.csv (copy of q09), outputs/sql_pandas_reconciliation.csv,
outputs/q01_unpaged_rows.txt and outputs/engine_comparison.csv.
"""
import re
import shutil
import sqlite3
import time

import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def frames_match(a, b):
    if a.shape != b.shape:
        return False
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            if not np.all(both_nan | np.isclose(xv, yv, atol=TOL, rtol=0)):
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


# ---------------------------------------------------------------- pandas versions
def pd_q02(subs, plans):
    m = subs.merge(plans, on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["churn_rate_pct"] = (100.0 * g["churned"] / g["subscribers"]).round(2)
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pd_q03(subs, plans):
    counts = subs.groupby("plan_id")["subscriber_id"].count()
    out = plans[["plan_id", "plan_name"]].copy()
    out["subscribers"] = out["plan_id"].map(counts).fillna(0).astype(int)
    return out.sort_values("plan_id")


def pd_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(subs):
    s = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s["row_num"] = s.groupby("city").cumcount() + 1
    s["rnk"] = s.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = s.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = s.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    s = s[s["row_num"] <= 3]
    return s[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]


def pd_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev_gb"] = g.shift(1)
    u["avg_3m"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    oct_ = u[u["month"] == "2026-10"].copy()
    oct_["usage_change_pct"] = (100.0 * (oct_["data_gb"] - oct_["prev_gb"]) / oct_["prev_gb"]).round(2)
    oct_["usage_3m_avg_gb"] = oct_["avg_3m"].round(2)
    oct_ = oct_.rename(columns={"data_gb": "usage_oct_gb", "prev_gb": "usage_sep_gb"})
    return oct_[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


DUCK_Q07 = """
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subs
)
SELECT * FROM ranked WHERE row_num <= 3 ORDER BY city, row_num
"""

DUCK_Q08 = """
WITH trend AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
    FROM usage
)
SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct, ROUND(avg_3m, 2) AS usage_3m_avg_gb
FROM trend WHERE month = '2026-10' ORDER BY subscriber_id
"""


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    import duckdb

    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    con = connect()
    queries = named_queries()
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    duck = duckdb.connect()
    duck.register("subs", subs)
    duck.register("usage", usage)

    sql = {name: pd.read_sql_query(queries[name], con) for name in
           ["q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations", "q07_top_per_city", "q08_usage_trend"]}
    others = [("q02_plan_summary", "pandas", pd_q02(subs, plans)),
              ("q03_plan_leftjoin", "pandas", pd_q03(subs, plans)),
              ("q05_set_operations", "pandas", pd_q05(tickets)),
              ("q07_top_per_city", "pandas", pd_q07(subs)),
              ("q08_usage_trend", "pandas", pd_q08(usage)),
              ("q07_top_per_city", "duckdb", duck.sql(DUCK_Q07).df())]
    rows = [{"query": q.split("_")[0], "engine": eng, "rows_sql": len(sql[q]), "rows_other": len(df),
             "match": frames_match(sql[q], df)} for q, eng, df in others]
    pd.DataFrame(rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"], flags=re.I)
    n = len(pd.read_sql_query(unpaged, con))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % n)

    timings = []
    for name in ["q07_top_per_city", "q08_usage_trend"]:
        _, secs = timed(lambda: pd.read_sql_query(queries[name], con))
        timings.append({"engine": "sqlite", "query": name.split("_")[0], "seconds": round(secs, 6)})
    _, secs = timed(lambda: pd_q07(subs))
    timings.append({"engine": "pandas", "query": "q07", "seconds": round(secs, 6)})
    _, secs = timed(lambda: pd_q08(usage))
    timings.append({"engine": "pandas", "query": "q08", "seconds": round(secs, 6)})
    _, secs = timed(lambda: duck.sql(DUCK_Q07).df())
    timings.append({"engine": "duckdb", "query": "q07", "seconds": round(secs, 6)})
    _, secs = timed(lambda: duck.sql(DUCK_Q08).df())
    timings.append({"engine": "duckdb", "query": "q08", "seconds": round(secs, 6)})
    pd.DataFrame(timings).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()
    duck.close()
    print(pd.DataFrame(rows))
    print("q01 unpaged rows:", n)
    print(pd.DataFrame(timings))


if __name__ == "__main__":
    main()

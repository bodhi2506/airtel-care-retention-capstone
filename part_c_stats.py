"""Part C: statistical evidence on the closed tickets.

Run: python part_c_stats.py
Writes outputs/descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv and error_rates.csv.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def closed_tickets():
    t = pd.read_csv("data/clean/tickets.csv")
    return t[t["resolution_hours"].notna()].reset_index(drop=True)


def descriptives(x):
    return pd.DataFrame([
        ("n", len(x)), ("mean", x.mean()), ("median", x.median()), ("std_sample", x.std(ddof=1)),
        ("std_population", x.std(ddof=0)), ("skew", x.skew()), ("q1", x.quantile(0.25)), ("q3", x.quantile(0.75)),
    ], columns=["metric", "value"])


def outliers(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    rows = [{"method": "iqr", "parameter": k, "count": int((x > q3 + k * iqr).sum())} for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    rows.append({"method": "zscore", "parameter": 3, "count": int((z.abs() > 3).sum())})
    return pd.DataFrame(rows)


def city_tvd(sample, population):
    p = population["city"].value_counts(normalize=True)
    s = sample["city"].value_counts(normalize=True)
    cities = p.index.union(s.index)
    return 0.5 * float((p.reindex(cities, fill_value=0) - s.reindex(cities, fill_value=0)).abs().sum())


def sampling(df):
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    mu = df["resolution_hours"].mean()
    return pd.DataFrame([{"method": m, "n": len(s), "mean_error": abs(s["resolution_hours"].mean() - mu),
                          "city_tvd": city_tvd(s, df)} for m, s in samples.items()])


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = values.std(ddof=0) / np.sqrt(50)
    emp = means.std(ddof=1)
    return {"empirical_sd_of_means": round(float(emp), 4), "theoretical_se": round(float(se), 4),
            "ratio": round(float(emp / se), 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
            "skew_of_population": round(float(pd.Series(values).skew()), 4)}


def one_sample_t(x, mu0):
    n = len(x)
    t = (x.mean() - mu0) / (x.std(ddof=1) / np.sqrt(n))
    return t, n - 1, 2 * stats.t.sf(abs(t), n - 1)


def hypothesis_tests(df, agents):
    x = df["resolution_hours"]
    rows = []

    def add(test_id, description, statistic, dof, p):
        rows.append({"test_id": test_id, "description": description, "statistic": round(float(statistic), 4),
                     "df": int(dof), "p_value": float(p), "decision": "reject_H0" if p < ALPHA else "fail_to_reject_H0"})

    t, dof, p = one_sample_t(x, 24)
    add("T1", "one-sample t: mean resolution hours = 24", t, dof, p)

    weekday = pd.to_datetime(df["created_at"]).dt.dayofweek < 5
    a, b = x[weekday], x[~weekday]
    t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    dof = len(a) + len(b) - 2
    add("T2", "two-sample t (Welch SE, n1+n2-2 df): weekday vs weekend mean hours", t, dof, 2 * stats.t.sf(abs(t), dof))

    d = agents["hours_before"] - agents["hours_after"]
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    add("T3", "paired t: agent hours before - after training = 0", t, len(d) - 1, 2 * stats.t.sf(abs(t), len(d) - 1))

    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
    f, p = stats.f_oneway(*groups)
    add("T4", "one-way ANOVA: equal mean hours in four metro cities", f, len(METROS) - 1, p)

    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
    add("T5", "chi-square independence: channel mix vs metro city", chi2, dof, p)
    return pd.DataFrame(rows)


def confidence_intervals(df):
    rows = []
    for c in METROS:
        x = df.loc[df["city"] == c, "resolution_hours"]
        n, m, s = len(x), x.mean(), x.std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append({"city": c, "n": n, "mean": round(m, 4), "ci_low": round(m - h, 4), "ci_high": round(m + h, 4)})
    return pd.DataFrame(rows)


def error_rates(values):
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        population = values - values.mean() + true_mean
        rng = np.random.default_rng(11)
        crit = stats.t.ppf(0.975, n - 1)
        rejections = 0
        for _ in range(2000):
            s = rng.choice(population, size=n, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(n))
            rejections += abs(t) > crit
        rows.append({"true_mean": true_mean, "sample_size": n, "rejection_rate": rejections / 2000})
    return pd.DataFrame(rows)


def main():
    os.makedirs("outputs", exist_ok=True)
    df = closed_tickets()
    x = df["resolution_hours"]
    values = x.to_numpy()
    descriptives(x).round(4).to_csv("outputs/descriptives.csv", index=False)
    outliers(x).to_csv("outputs/outliers.csv", index=False)
    sampling(df).round(4).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(values), f, indent=2)
    hypothesis_tests(df, pd.read_csv("data/agents.csv")).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(values).to_csv("outputs/error_rates.csv", index=False)
    for name in ["descriptives", "outliers", "sampling", "hypothesis_tests", "confidence_intervals", "error_rates"]:
        print(pd.read_csv("outputs/%s.csv" % name).to_string(), "\n")
    print(open("outputs/clt.json").read())


if __name__ == "__main__":
    main()

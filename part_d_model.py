"""Part D: churn model, leakage check, model comparison, imbalance handling, threshold by money, scoring.

Run: python part_d_model.py   (reads outputs/subscriber_features.csv; every random choice uses 42)
"""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]
CONTACT_COST, RETAIN_RATE, VALUE = 500, 0.35, 4800


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr(**kw):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kw)


def load():
    df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=False, na_values=[""])
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def leak_columns(df):
    return pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"].astype(float),
                         "cancellation_reason": df["cancellation_reason"].fillna("").ne("").astype(float)})


def net_value(tp, fp, cost=CONTACT_COST):
    return tp * RETAIN_RATE * VALUE - (tp + fp) * cost


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Task 1: split and lazy baseline
    lazy = np.zeros(len(y_te), dtype=int)
    split = {"train_rows": len(X_tr), "test_rows": len(X_te), "train_churners": int(y_tr.sum()),
             "test_churners": int(y_te.sum()), "lazy_accuracy": round(accuracy_score(y_te, lazy), 4),
             "lazy_recall": recall_score(y_te, lazy, zero_division=0)}

    # Task 2: leakage scan on all rows, then the clean vs with_leaks comparison
    scan_frame = df[NUMERIC].copy()
    scan_frame["avg_resolution_hours"] = scan_frame["avg_resolution_hours"].fillna(scan_frame["avg_resolution_hours"].median())
    scan_frame = pd.concat([scan_frame, leak_columns(df)], axis=1)
    scan = []
    for col in scan_frame.columns:
        a = roc_auc_score(y, scan_frame[col])
        auc = max(a, 1 - a)
        scan.append({"feature": col, "single_feature_auc": round(auc, 4), "flagged": auc >= 0.90})
    pd.DataFrame(scan).sort_values("single_feature_auc", ascending=False).to_csv("outputs/leakage_scan.csv", index=False)

    leaks = leak_columns(df)
    rows = []
    for variant, cols in [("clean", X), ("with_leaks", pd.concat([X, leaks], axis=1))]:
        tr, te = cols.loc[X_tr.index], cols.loc[X_te.index]
        model = pipeline(lr()).fit(tr, y_tr)
        coefs = np.abs(model[-1].coef_[0])
        largest = coefs.max()
        rows.append({"variant": variant, "test_auc": round(roc_auc_score(y_te, model.predict_proba(te)[:, 1]), 4),
                     "largest_abs_coefficient": round(float(largest), 4),
                     "median_abs_other_coefficients": round(float(np.median(np.delete(coefs, coefs.argmax()))), 4)})
    pd.DataFrame(rows).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3: sixteen model families with cross-validation on the training rows
    models = {"lr": lr()}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in (0.1, 0.5):
        models["gb_lr%s" % rate] = GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100,
                                                              random_state=SEED)
    comparison = []
    for name, model in models.items():
        res = cross_validate(pipeline(model), X_tr, y_tr, cv=cv(), scoring=["f1", "roc_auc", "accuracy"],
                             return_train_score=True)
        auc_m, auc_s = res["test_roc_auc"].mean(), res["test_roc_auc"].std(ddof=1)
        comparison.append({"model": name, "cv_f1_mean": res["test_f1"].mean(), "cv_f1_std": res["test_f1"].std(ddof=1),
                           "cv_auc_mean": auc_m, "cv_auc_std": auc_s, "cv_auc_low": auc_m - 2 * auc_s,
                           "cv_auc_high": auc_m + 2 * auc_s, "cv_accuracy_mean": res["test_accuracy"].mean(),
                           "train_accuracy_mean": res["train_accuracy"].mean(), "fit_seconds_mean": res["fit_time"].mean()})
    pd.DataFrame(comparison).round(4).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: imbalance three ways, scored on the test rows at 0.5
    imputer = SimpleImputer(strategy="median").fit(X_tr)
    scaler = StandardScaler().fit(imputer.transform(X_tr))
    Xs_tr, Xs_te = scaler.transform(imputer.transform(X_tr)), scaler.transform(imputer.transform(X_te))
    X_sm, y_sm = SMOTE(random_state=SEED).fit_resample(Xs_tr, y_tr)
    split["smote_train_rows"], split["smote_train_churners"] = int(len(y_sm)), int(y_sm.sum())
    imbalance = []
    for strategy, model, (fx, fy) in [("none", lr(), (Xs_tr, y_tr)),
                                      ("class_weight_balanced", lr(class_weight="balanced"), (Xs_tr, y_tr)),
                                      ("smote", lr(), (X_sm, y_sm))]:
        model.fit(fx, fy)
        pred, prob = model.predict(Xs_te), model.predict_proba(Xs_te)[:, 1]
        imbalance.append({"strategy": strategy, "accuracy": accuracy_score(y_te, pred),
                          "precision": precision_score(y_te, pred, zero_division=0), "recall": recall_score(y_te, pred),
                          "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, prob)})
    pd.DataFrame(imbalance).round(4).to_csv("outputs/imbalance_comparison.csv", index=False)
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)

    # Task 5: threshold by money
    plain = pipeline(lr()).fit(X_tr, y_tr)
    prob = plain.predict_proba(X_te)[:, 1]
    table = []
    for t in THRESHOLDS:
        pred = (prob >= t).astype(int)
        tp = int(((pred == 1) & (y_te == 1)).sum())
        fp = int(((pred == 1) & (y_te == 0)).sum())
        fn = int(((pred == 0) & (y_te == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        table.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                      "recall": round(recall, 4), "f1": round(f1, 4), "net_value_inr": round(net_value(tp, fp), 2)})
    table = pd.DataFrame(table)
    table.to_csv("outputs/threshold_table.csv", index=False)
    best = table.sort_values(["net_value_inr", "threshold"], ascending=[False, True]).iloc[0]
    best_f1 = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    T = float(best["threshold"])
    doubled = table.assign(net_value_doubled=lambda d: net_value(d["tp"], d["fp"], cost=2 * CONTACT_COST))
    best_doubled = doubled.sort_values(["net_value_doubled", "threshold"], ascending=[False, True]).iloc[0]
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": T, "net_value_inr": float(best["net_value_inr"]),
                   "f1_optimal_threshold": float(best_f1["threshold"]),
                   "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"]),
                   "doubled_cost_threshold": float(best_doubled["threshold"]),
                   "doubled_cost_net_value_inr": float(best_doubled["net_value_doubled"])}, f, indent=2)

    # Task 6: coefficients and out-of-fold scores for everyone
    pd.DataFrame({"feature": X.columns, "coefficient": plain[-1].coef_[0].round(4)}).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    oof = cross_val_predict(pipeline(lr()), X, y, cv=cv(), method="predict_proba")[:, 1].round(4)
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band})
    scores.to_csv("outputs/churn_scores.csv", index=False)
    summary = {"oof_roc_auc": round(roc_auc_score(y, oof), 4), "threshold": T,
               "rows_per_band": {b: int((band == b).sum()) for b in ["High", "Medium", "Low"]},
               "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in ["High", "Medium", "Low"]}}
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(split))
    print(pd.read_csv("outputs/leakage_scan.csv").to_string())
    print(pd.read_csv("outputs/leakage_model_comparison.csv").to_string())
    print(pd.read_csv("outputs/model_comparison.csv")[["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]].to_string())
    print(pd.read_csv("outputs/imbalance_comparison.csv").to_string())
    print(table.to_string())
    print(open("outputs/chosen_threshold.json").read())
    print(pd.read_csv("outputs/lr_coefficients.csv").to_string())
    print(json.dumps(summary))


if __name__ == "__main__":
    start = time.time()
    main()
    print("seconds", round(time.time() - start, 1))

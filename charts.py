"""Part C, Task 5: chart functions. Each returns a matplotlib Figure (Agg backend) and never saves a file.
Every title states the finding with its number."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    closed = _closed(tickets)
    means = closed[closed["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(means.index, means.values, color="#4C72B0")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    slowest = means.idxmax()
    ax.set_title("%s is slowest: %.1f h mean vs %.1f h in %s" % (slowest, means.max(), means.min(), means.idxmin()))
    return fig


def chart_resolution_hist(tickets):
    hours = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(hours, bins=30, color="#55A868")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Right-skewed: median %.1f h, mean %.1f h" % (hours.median(), hours.mean()))
    return fig


def chart_corr_heatmap(features):
    num = features.select_dtypes("number")
    corr = num.corr()
    target = corr["churned"].drop("churned").abs()
    top = target.idxmax()
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(corr, ax=ax, cmap="vlag", vmin=-1, vmax=1, annot=False, cbar=True)
    ax.set_title("Strongest link to churn: %s (r = %.2f)" % (top, corr.loc[top, "churned"]))
    fig.tight_layout()
    return fig

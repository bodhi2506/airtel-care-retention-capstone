"""Part E3: input guard rails and a sliding-window rate limiter.

Run: python guards.py   (writes outputs/guard_results.csv and outputs/rate_limit_results.csv)
"""
import os
import re
from collections import deque

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
MAX_CHARS = 300
REPEAT = re.compile(r"(.)\1{7,}")  # any character 8 or more times in a row


def guard(text):
    """Return the first matching decision: empty, too_long, blocked_keyword, repeated_chars, else allow."""
    text = text or ""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    low = text.lower()
    if any(k in low for k in BLOCKED):
        return "blocked_keyword"
    if REPEAT.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls allowed calls fall in (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.allowed_times = deque()

    def allow(self, timestamp):
        while self.allowed_times and self.allowed_times[0] <= timestamp - self.window:
            self.allowed_times.popleft()
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False  # a denied call is not counted


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    rows = []
    for r in tests.itertuples(index=False):
        got = guard(r.text)
        rows.append({"test_id": r.test_id, "expected": r.expected, "got": got, "pass": got == r.expected})
    pd.DataFrame(rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl = [{"index": i, "timestamp": t, "allowed": limiter.allow(t)} for i, t in enumerate(stamps)]
    pd.DataFrame(rl).to_csv("outputs/rate_limit_results.csv", index=False)
    print(pd.DataFrame(rows))
    print(pd.DataFrame(rl))


if __name__ == "__main__":
    main()

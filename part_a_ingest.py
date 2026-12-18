"""Part A, Task 2: ingest the tickets from the paginated, rate-limited service.

Run: python part_a_ingest.py   (writes outputs/ingest_report.json)
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5


class FetchError(RuntimeError):
    """Raised when the service refuses a request that must not be retried (400 or 401)."""

    def __init__(self, status_code):
        super().__init__("request failed with HTTP status %d" % status_code)
        self.status_code = status_code


def _auth_headers():
    # The token is read from the environment and never printed or logged.
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch every page until the first empty page; return (rows, stats).

    429 -> wait Retry-After seconds when present (read with exactly headers.get("Retry-After")),
           otherwise 1, 2, 4, ... seconds; then retry the same page.
    Timeout -> wait 1, 2, 4, ... seconds and retry.
    5 consecutive failures on one page -> raise.
    400 / 401 -> raise RuntimeError (FetchError) with the status code, no retry.
    Every wait goes through the injected sleep() and is recorded in stats.
    """
    if headers is None:
        headers = _auth_headers()
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0,
             "simulated_wait_seconds": 0, "waits": []}
    rows = []
    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError("page %d failed %d times in a row" % (page, failures))
                wait = 2 ** (failures - 1)
                stats["waits"].append(wait)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if resp.status_code in (400, 401):
                raise FetchError(resp.status_code)
            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError("page %d failed %d times in a row" % (page, failures))
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** (failures - 1)
                stats["waits"].append(wait)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue
            if not resp.ok:
                raise FetchError(resp.status_code)
            break
        batch = resp.json()
        if not batch:
            break
        stats["pages_with_data"] += 1
        rows.extend(batch)
        page += 1
    stats["raw_rows_fetched"] = len(rows)
    return rows, stats


def dedupe(rows):
    """Drop repeated ticket_id values, keeping the first occurrence."""
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def auth_failure_check():
    """Call a fresh service once without the header, through the same error handling."""
    api = MockTicketAPI()
    try:
        fetch_all(api, sleep=lambda s: None, headers={})
    except FetchError as e:
        return e.status_code, api.calls > 1
    return None, api.calls > 1


def ingest():
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    unique = dedupe(rows)
    return unique, stats, len(rows) - len(unique)


def main():
    unique, stats, dropped = ingest()
    status, retried = auth_failure_check()
    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": len(unique),
        "duplicates_removed": dropped,
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

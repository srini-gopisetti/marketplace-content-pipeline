"""The daily email: listing alerts, content status and the price benchmark, in one message.

    python daily_report.py                 # to DAILY_REPORT_EMAIL (.env)
    python daily_report.py --to a@b.com
    python daily_report.py --no-email      # build the files, print the email
    python daily_report.py --parts status  # only some parts (default: DAILY_REPORT_PARTS in .env)

Which parts a machine sends is DAILY_REPORT_PARTS (alerts, status, benchmark; comma
separated). Unset means alerts,status: the price benchmark has product cost and margins
and goes out only where it's named (the pricing-side machine). DAILY_REPORT_EMAIL can
hold several addresses, comma separated. The status sheet reads this machine's files
(review records, copy, decisions), so it belongs on the machine where the work is done.

Each part runs on its own: if Snowflake fails (VPN off, sign-in expired) the
email still goes out with the content status and says what failed. Runs
are logged to reports/_daily/log.jsonl. Scheduled by the LaunchAgent in
ops/com.northwind.contentpipeline.daily.plist (see install_daily.sh).

Read-only: it never approves, publishes or spends API credit.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import traceback
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
LOG = ROOT / "reports" / "_daily" / "log.jsonl"


def alerts_part() -> tuple[list[str], list[Path]]:
    from pipeline.alerts import listing_alerts
    js, res = listing_alerts.run(None, None)
    return ["LISTING ALERTS", *listing_alerts.email_lines(res)], [js.with_suffix(".xlsx")]


def status_part() -> tuple[list[str], list[Path]]:
    from pipeline.cli import content_flow
    w = content_flow.World()
    rows = [content_flow.status(s, w) for s in sorted(content_flow._all_skus())]
    path = content_flow.OUT / f"status_{datetime.date.today():%Y%m%d}.xlsx"
    content_flow.write_xlsx(rows, path)
    return ["Content status", *("  " + l for l in content_flow.summary(rows).splitlines())], [path]


def benchmark_part() -> tuple[list[str], list[Path]]:
    """Prices refreshed for every SKU already matched; new lists in the inbox matched first.
    The workbook has product cost and cost to serve: DAILY_REPORT_EMAIL only."""
    from pipeline.pricing import price_benchmark
    path, lines = price_benchmark.daily_refresh()
    return lines, [path] if path else []


ALL_PARTS = (("Listing alerts", "alerts_part", "alerts"), ("Content status", "status_part", "status"),
             ("Price benchmark", "benchmark_part", "benchmark"))
DEFAULT_PARTS = "alerts,status"   # never the benchmark unless named


def parts(spec: str | None = None) -> tuple[tuple[str, str], ...]:
    want = {x.strip().lower() for x in (spec or os.environ.get("DAILY_REPORT_PARTS") or DEFAULT_PARTS).split(",")}
    bad = want - {k for _, _, k in ALL_PARTS}
    if bad:
        raise SystemExit(f"unknown part(s) {', '.join(sorted(bad))}: use alerts, status, benchmark")
    return tuple((n, f) for n, f, k in ALL_PARTS if k in want)


RETRY_EVERY_MIN = 15   # a part that fails (VPN not up yet after wake, sign-in timed out) is retried
RETRIES = 4            # ... up to this many times, so the email waits about an hour at most


def build(retry: bool = True, spec: str | None = None) -> tuple[str, str, list[Path], dict]:
    import time
    PARTS = parts(spec)
    today = datetime.date.today()
    done: dict[str, tuple[list[str], list[Path]]] = {}
    errors: dict[str, str] = {}
    for attempt in range(1 + (RETRIES if retry else 0)):
        for name, fn in PARTS:
            if name in done:
                continue
            try:
                done[name] = globals()[fn]()
                errors.pop(name, None)
            except BaseException as e:  # SystemExit from a sign-in failure too
                if isinstance(e, KeyboardInterrupt):
                    raise
                errors[name] = f"{type(e).__name__}: {e}".strip()[:500]
                traceback.print_exc()
        if not errors:
            break
        if attempt < (RETRIES if retry else 0):
            print(f"{', '.join(errors)} failed; retrying in {RETRY_EVERY_MIN} min", flush=True)
            time.sleep(RETRY_EVERY_MIN * 60)
    body, files = [], []
    if errors:
        body += [f"NOT INCLUDED TODAY: {', '.join(errors)}.",
                 "  Snowflake / ProductHub couldn't be reached" + (f" after {RETRIES + 1} tries over about "
                 f"{RETRIES * RETRY_EVERY_MIN} minutes" if retry else "") + ". Usually the VPN wasn't connected or "
                 "the browser sign-in needed a click.",
                 "  To get them now: connect the VPN and open Content Pipeline Daily (Applications), "
                 "or run: python daily_report.py", ""]
    for name, _ in PARTS:
        if name in done:
            lines, paths = done[name]
            body += lines + [""]
            files += [p for p in paths if p and Path(p).exists()]
    result = {name: ("ok" if name in done else errors.get(name, "")) for name, _ in PARTS}
    failed = list(errors)
    subject = (f"Content pipeline daily, {today:%a %b %-d}"
               + (f": {', '.join(failed)} NOT included" if failed else ""))
    names = [n for n, _ in PARTS]
    body += ["Files attached. Open the app for details: "
             + ", ".join(w for n, w in (("Listing alerts", "Listing content > Listing alerts"),
                                         ("Content status", "Overview > To do"),
                                         ("Price benchmark", "Pricing > Price benchmark")) if n in names) + "."]
    if "Price benchmark" in names:
        body += ["New SKU lists for the benchmark: drop the file in reports/_benchmark/daily/inbox/ and the "
                 "next run matches it.", "The price benchmark has costs and margins: keep it within the pricing team."]
    body += ["Sent from the content pipeline."]
    return subject, "\n".join(body), files, result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--to", help="default: DAILY_REPORT_EMAIL in .env")
    ap.add_argument("--no-email", action="store_true")
    ap.add_argument("--no-retry", action="store_true", help="don't wait and retry parts that fail")
    ap.add_argument("--parts", help="alerts,status,benchmark (default: DAILY_REPORT_PARTS, else alerts,status)")
    a = ap.parse_args(argv)
    from pipeline.images import batch_runner
    batch_runner._load_env()
    os.chdir(ROOT)
    started = datetime.datetime.now()
    subject, body, files, result = build(retry=not a.no_retry, spec=a.parts)
    to = a.to or os.environ.get("DAILY_REPORT_EMAIL")
    sent = "not asked"
    if a.no_email:
        print(subject, body, *files, sep="\n")
    elif not to:
        sent = "no address: set DAILY_REPORT_EMAIL in .env or pass --to"
    else:
        from pipeline.shared import mailer
        _, sent = mailer.send(to, subject, body, files)
    print(sent)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps({"started": started.isoformat(timespec="seconds"),
                            "seconds": round((datetime.datetime.now() - started).total_seconds()),
                            "parts": result, "email": sent, "files": [str(p) for p in files]}) + "\n")


if __name__ == "__main__":
    main()

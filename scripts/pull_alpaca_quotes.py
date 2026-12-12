"""Bid and ask at the entry and exit minutes of the call portfolio, from Alpaca (SIP NBBO).

Run on your own computer, in the folder that holds quote_requests.csv:

    export APCA_API_KEY_ID=...        # your Alpaca key (paper or live, the free plan is enough)
    export APCA_API_SECRET_KEY=...
    python3 pull_alpaca_quotes.py

Only the Python standard library is used. For each (symbol, time) row it asks for the first
consolidated quote at or after that time and writes it to quotes_out.csv (symbol, time, bid, ask,
sizes). Several requests run at once, so slow round trips do not slow the run down; the total stays
under Alpaca's free limit of 200 requests a minute, so about 15,000 rows take about 80 minutes.
It is safe to stop and run again: rows already in quotes_out.csv are skipped.
"""

import csv
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY, SECRET = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
if not KEY or not SECRET:
    sys.exit("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY first (see the top of this file).")
IN, OUT = "quote_requests.csv", "quotes_out.csv"
PER_MIN, WORKERS = 190, 24
FIELDS = ["symbol", "at_utc", "quote_utc", "bid", "ask", "bid_size", "ask_size", "status"]

done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        done = {(r["symbol"], r["at_utc"]) for r in csv.DictReader(f)}
with open(IN) as f:
    todo = [r for r in csv.DictReader(f) if (r["symbol"], r["at_utc"]) not in done]
print(f"{len(done)} done, {len(todo)} to go (about {len(todo) / PER_MIN:.0f} minutes)", flush=True)

new = not os.path.exists(OUT)
out = open(OUT, "a", newline="")  # noqa: SIM115 (kept open for the whole run; flushed and synced as rows arrive)
w = csv.DictWriter(out, fieldnames=FIELDS)
if new:
    w.writeheader()
lock, pace = threading.Lock(), threading.Lock()
next_slot = [time.time()]
fatal = []


def wait_turn():
    """Hand out request slots 60/PER_MIN seconds apart, whatever the number of threads."""
    with pace:
        now = time.time()
        slot = max(now, next_slot[0])
        next_slot[0] = slot + 60 / PER_MIN
    if slot > now:
        time.sleep(slot - now)


def get(symbol, at):
    q = urllib.parse.urlencode({"start": at, "limit": 1, "feed": "sip"})
    url = f"https://data.alpaca.markets/v2/stocks/{urllib.parse.quote(symbol)}/quotes?{q}"
    req = urllib.request.Request(
        url, headers={"APCA-API-KEY-ID": KEY, "APCA-API-SECRET-KEY": SECRET}
    )
    for attempt in range(6):
        wait_turn()
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(15)
                continue
            if e.code in (400, 404, 422):
                return {"error": e.code}
            if e.code in (401, 403):
                fatal.append(
                    f"Alpaca refused the key ({e.code}). Check APCA_API_KEY_ID / APCA_API_SECRET_KEY."
                )
                return {"fatal": True}
            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (attempt + 1))
    return {"error": "gave up"}


t0, n = time.time(), [0]


def one(r):
    if fatal:
        return
    res = get(r["symbol"], r["at_utc"])
    if res.get("fatal"):
        return
    qs = res.get("quotes") or []
    if qs:
        x = qs[0]
        row = {
            "quote_utc": x.get("t"),
            "bid": x.get("bp"),
            "ask": x.get("ap"),
            "bid_size": x.get("bs"),
            "ask_size": x.get("as"),
            "status": "ok",
        }
    else:
        row = {
            "quote_utc": "",
            "bid": "",
            "ask": "",
            "bid_size": "",
            "ask_size": "",
            "status": str(res.get("error", "no quote")),
        }
    with lock:
        w.writerow({"symbol": r["symbol"], "at_utc": r["at_utc"], **row})
        n[0] += 1
        if n[0] % 50 == 0:
            out.flush()
            os.fsync(out.fileno())
            el = (time.time() - t0) / 60
            print(
                f"{n[0]}/{len(todo)}  {el:.1f} min, about {(len(todo) - n[0]) / (n[0] / el):.0f} min left",
                flush=True,
            )


with ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(one, todo))
out.flush()
os.fsync(out.fileno())
out.close()
if fatal:
    sys.exit(fatal[0])
print(f"done: {n[0]} rows in {(time.time() - t0) / 60:.1f} min -> {OUT}")

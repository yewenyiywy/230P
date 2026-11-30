"""Earnings press-release text from EDGAR: the words that go with the numbers.

An earnings 8-K (Item 2.02) carries the press release as Exhibit 99.1. For every event
in interim/earnings_events.parquet that was matched to an 8-K (`k8_utc`), this module

    1. finds the filing in the company's EDGAR submissions feed (same acceptance minute),
    2. downloads the filing's full text file (one request per filing),
    3. takes the first EX-99 exhibit and turns its HTML into plain text,

and writes raw/edgar/press_releases.parquet (event_id, accession, accepted_utc, text).
`WrdsEarningsSource.articles` puts the text in `body`, readable from `accepted_utc`
(`data.text_clock: filing`) or from the release (`release`).

Number tables are dropped: the numbers already enter the study from IBES, and what the
text rung has to add is the language around them (outlook, drivers, tone).

Needs SEC_USER_AGENT="Name email". SEC fair access: fewer than 10 requests per second.
Resumable: events already in the output are skipped. Written against EDGAR's documented
formats; run `newsalpha pull-press --limit 20` and read a few texts before a full pull.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)
SLEEP = 0.13
SUBMISSIONS = "https://data.sec.gov/submissions/"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data/"
MATCH_SECONDS = 90
MAX_TEXT_CHARS = 60_000

_DOC = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)
_TYPE = re.compile(r"<TYPE>([^\n<]+)", re.I)
_FILENAME = re.compile(r"<FILENAME>([^\n<]+)", re.I)
_TEXT = re.compile(r"<TEXT>(.*?)</TEXT>", re.S | re.I)
_TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)
_DROP = re.compile(r"<(script|style|head)\b.*?</\1>", re.S | re.I)
_BREAK = re.compile(r"<(?:br|/p|/div|/tr|/h[1-6]|/li)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")
_BINARY = (".pdf", ".jpg", ".jpeg", ".gif", ".png", ".zip", ".xls", ".xlsx")


# ---------------------------------------------------------------- parsing (pure functions)
def _strip_tags(fragment: str) -> str:
    return html.unescape(_TAG.sub(" ", fragment))


def _is_number_table(table_html: str) -> bool:
    text = re.sub(r"\s+", "", _strip_tags(table_html))
    if len(text) < 40:
        return False
    digits = sum(ch.isdigit() or ch in "$%,.()-" for ch in text)
    return digits / len(text) > 0.3


def html_to_text(doc: str, drop_number_tables: bool = True) -> str:
    """Exhibit HTML -> paragraphs of plain text, one per line."""
    doc = _DROP.sub(" ", doc)
    if drop_number_tables:
        doc = _TABLE.sub(lambda m: " " if _is_number_table(m.group(0)) else m.group(0), doc)
    doc = _BREAK.sub("\n", doc)
    lines = [re.sub(r"[ \t\xa0]+", " ", ln).strip() for ln in _strip_tags(doc).splitlines()]
    return "\n".join(ln for ln in lines if ln)[:MAX_TEXT_CHARS]


def press_release_from_submission(full_text: str) -> str | None:
    """The first text EX-99 exhibit of a filing's full .txt submission (EX-99.1 preferred)."""
    best: tuple[int, str] | None = None
    for block in _DOC.findall(full_text):
        t, f, body = _TYPE.search(block), _FILENAME.search(block), _TEXT.search(block)
        if not t or not body:
            continue
        doc_type = t.group(1).strip().upper()
        if not doc_type.startswith("EX-99"):
            continue
        if f and f.group(1).strip().lower().endswith(_BINARY):
            continue
        rank = 0 if doc_type in ("EX-99.1", "EX-99.01") else 1
        if best is None or rank < best[0]:
            best = (rank, body.group(1))
    if best is None:
        return None
    text = html_to_text(best[1])
    return text if len(text) >= 200 else None  # a stub exhibit is no press release


def filings_table(feed: dict) -> pd.DataFrame:
    """Columnar filings block of a submissions JSON -> 8-K rows with Item 2.02."""
    f = pd.DataFrame(
        {
            "form": feed["form"],
            "items": feed.get("items", [""] * len(feed["form"])),
            "accession": feed["accessionNumber"],
            "accepted_utc": pd.to_datetime(feed["acceptanceDateTime"], utc=True, errors="coerce"),
        }
    )
    f = f[(f["form"] == "8-K") & f["items"].astype(str).str.contains("2.02", regex=False)]
    return f.dropna(subset=["accepted_utc"])


def match_filings(events: pd.DataFrame, filings: pd.DataFrame) -> pd.DataFrame:
    """Each event's 8-K: same cik, acceptance within MATCH_SECONDS of the event's `k8_utc`."""
    if events.empty or filings.empty:
        return pd.DataFrame(columns=["event_id", "cik", "accession", "accepted_utc"])
    e = events.dropna(subset=["k8_utc"]).sort_values("k8_utc")
    f = filings.sort_values("accepted_utc")
    m = pd.merge_asof(
        e[["event_id", "cik", "k8_utc"]],
        f[["cik", "accession", "accepted_utc"]],
        left_on="k8_utc",
        right_on="accepted_utc",
        by="cik",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=MATCH_SECONDS),
    )
    return m.dropna(subset=["accession"])[["event_id", "cik", "accession", "accepted_utc"]]


# ---------------------------------------------------------------- EDGAR access
class Edgar:
    def __init__(self, session: requests.Session | None = None, sleep: float = SLEEP):
        ua = os.environ.get("SEC_USER_AGENT", "")
        if session is None:
            if "@" not in ua:
                raise RuntimeError('Set SEC_USER_AGENT="Your Name your@email" (SEC fair access)')
            session = requests.Session()
            session.headers.update({"User-Agent": ua})
        self.session, self.sleep = session, sleep

    def _get(self, url: str) -> requests.Response | None:
        for attempt in range(4):
            try:
                r = self.session.get(url, timeout=60)
                time.sleep(self.sleep)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                return r
            except requests.RequestException:
                time.sleep(2**attempt)
        log.warning("EDGAR gave up on %s", url)
        return None

    def filings(self, cik: int, since: pd.Timestamp) -> pd.DataFrame:
        """All Item 2.02 8-Ks of a company accepted since `since` (recent feed + older pages)."""
        r = self._get(f"{SUBMISSIONS}CIK{int(cik):010d}.json")
        if r is None:
            return pd.DataFrame(columns=["cik", "accession", "accepted_utc"])
        try:
            feed = r.json()["filings"]
            parts = [filings_table(feed["recent"])]
            for page in feed.get("files", []):
                if pd.Timestamp(page.get("filingTo", "2100-01-01"), tz="UTC") < since:
                    continue
                pr = self._get(SUBMISSIONS + page["name"])
                if pr is not None:
                    parts.append(filings_table(pr.json()))
        except (KeyError, json.JSONDecodeError, ValueError) as e:
            log.warning("EDGAR feed for cik %s unreadable: %s", cik, e)
            return pd.DataFrame(columns=["cik", "accession", "accepted_utc"])
        out = pd.concat(parts, ignore_index=True)
        return out[out["accepted_utc"] >= since].assign(cik=int(cik))

    def submission_text(self, cik: int, accession: str) -> str | None:
        r = self._get(f"{ARCHIVES}{int(cik)}/{accession.replace('-', '')}/{accession}.txt")
        return None if r is None else r.text


# ---------------------------------------------------------------- the pull
def fetch_press_releases(
    root: str | Path,
    edgar: Edgar | None = None,
    limit: int | None = None,
    flush_every: int = 200,
) -> pd.DataFrame:
    """Download the press release of every 8-K-matched event not yet in the output."""
    from newsalpha.data.prep.earnings import _cik_map

    root = Path(root)
    raw = root / "raw"
    out_path = raw / "edgar" / "press_releases.parquet"
    events = pd.read_parquet(root / "interim" / "earnings_events.parquet")
    events["k8_utc"] = pd.to_datetime(events["k8_utc"], utc=True)
    ccm = pd.read_parquet(raw / "wrds_earnings" / "ccm_cik.parquet")
    events = events.dropna(subset=["k8_utc"]).merge(_cik_map(raw, ccm), on="permno")

    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["event_id"])
    todo = events[~events["event_id"].isin(done["event_id"])].sort_values("k8_utc")
    if limit:
        todo = todo.head(limit)
    log.info("press releases: %d already pulled, %d to pull", len(done), len(todo))
    if todo.empty:
        return done
    edgar = edgar or Edgar()

    rows: list[dict] = []

    def flush() -> pd.DataFrame:
        nonlocal done, rows
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done = done.drop_duplicates("event_id", keep="last")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            done.to_parquet(out_path, index=False)
            rows = []
        return done

    for i, (cik, ev) in enumerate(todo.groupby("cik"), 1):
        matched = match_filings(
            ev, edgar.filings(int(cik), ev["k8_utc"].min() - pd.Timedelta(days=1))
        )
        hit = set(matched["event_id"])
        for m in matched.itertuples():
            sub = edgar.submission_text(int(cik), m.accession)
            text = press_release_from_submission(sub) if sub else None
            rows.append(
                {
                    "event_id": m.event_id,
                    "accession": m.accession,
                    "accepted_utc": m.accepted_utc,
                    "text": text or "",
                }
            )
        for eid in set(ev["event_id"]) - hit:  # remember misses so a rerun does not retry them
            rows.append({"event_id": eid, "accession": "", "accepted_utc": pd.NaT, "text": ""})
        if len(rows) >= flush_every:
            flush()
            log.info("press releases: %d companies done", i)
    done = flush()
    with_text = (done["text"].str.len() > 0).sum()
    log.info("press releases: %d events, %d with text", len(done), with_text)
    return done

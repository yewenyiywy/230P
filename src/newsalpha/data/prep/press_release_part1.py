"""Press releases (8-K EX-99.1) for the B2/B3 rungs, reusing the Part 1 EDGAR cache.

Each event's release candidate comes from IBES and, when there is one, the EDGAR
acceptance time of its 8-K Item 2.02 (`earnings.build_earnings_events`). That 8-K's
exhibit EX-99.1 is the press release, the same document that crosses the newswire at
the release minute, so its text is known at tau (the timing rule of the study).

Sources, in order:
    filings already downloaded by the Part 1 notebook (`data.edgar_dirs`, read only)
    our own cache <root>/raw/edgar/filings/<cik>/<accession>.json.gz
    EDGAR itself (SEC_USER_AGENT required; < 10 requests per second)

Output: interim/press_releases.parquet, one row per event with text:
    event_id, cik, accession, accepted_utc, doc_type, n_chars, text
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)
TEXT_CHARS = 40_000


# ---------------------------------------------------------------- filing index
def filings_index(root: Path, edgar_dirs: list[Path]) -> pd.DataFrame:
    """(cik, accession, accepted_utc) of 8-Ks: the Part 1 filing list plus every cached
    EDGAR submissions feed (which covers the most recent filings)."""
    parts = []
    f8 = root / "raw" / "edgar" / "edgar_8k_filings.parquet"
    if f8.exists():
        parts.append(pd.read_parquet(f8, columns=["cik", "accession", "accepted_utc"]))
    for d in [root / "raw" / "edgar", *edgar_dirs]:
        for fp in sorted((d / "submissions").glob("CIK*.json")):
            rec = json.loads(fp.read_text())["filings"]["recent"]
            df = pd.DataFrame(
                {
                    "cik": int(fp.stem[3:]),
                    "accession": rec["accessionNumber"],
                    "form": rec["form"],
                    "accepted_utc": pd.to_datetime(
                        rec["acceptanceDateTime"], utc=True, format="ISO8601"
                    ),
                }
            )
            parts.append(df[df["form"] == "8-K"].drop(columns="form"))
    idx = pd.concat(parts, ignore_index=True)
    idx["cik"] = idx["cik"].astype("int64")
    idx["accepted_utc"] = pd.to_datetime(idx["accepted_utc"], utc=True)
    return idx.drop_duplicates(["cik", "accession"]).reset_index(drop=True)


def match_filings(
    events: pd.DataFrame, idx: pd.DataFrame, permno_cik: pd.DataFrame
) -> pd.DataFrame:
    """event_id -> (cik, accession) of the 8-K whose acceptance time is the event's k8_utc."""
    ev = events.loc[events["k8_utc"].notna(), ["event_id", "permno", "k8_utc"]].copy()
    ev["k8_utc"] = pd.to_datetime(ev["k8_utc"], utc=True)
    pc = permno_cik[["permno", "cik"]].dropna().astype("int64").drop_duplicates()
    m = ev.merge(pc, on="permno").merge(
        idx.rename(columns={"accepted_utc": "k8_utc"}), on=["cik", "k8_utc"]
    )
    return m.drop_duplicates("event_id")[["event_id", "cik", "accession", "k8_utc"]]


# ---------------------------------------------------------------- EDGAR download
class _Limiter:
    def __init__(self, per_sec: float):
        self.gap, self.lock, self.last = 1.0 / per_sec, threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            sleep = self.last + self.gap - now
            if sleep > 0:
                time.sleep(sleep)
            self.last = max(now, self.last + self.gap)


_limit = _Limiter(8.0)
_local = threading.local()


def _get(url: str) -> requests.Response | None:
    if getattr(_local, "s", None) is None:
        ua = os.environ.get("SEC_USER_AGENT", "")
        if "@" not in ua:
            raise RuntimeError('SEC_USER_AGENT must be "Name email@domain" to download from EDGAR')
        _local.s = requests.Session()
        _local.s.headers.update({"User-Agent": ua})
    for attempt in range(4):
        _limit.wait()
        try:
            r = _local.s.get(url, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 503):
                time.sleep(2**attempt * 5)
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            time.sleep(2**attempt)
    return None


def _clean_ws(t: str) -> str:
    t = re.sub(r"[\xa0 -  　]", " ", t).replace("​", "")
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = re.sub(r" ?\n[ \n]*", "\n", t)
    return t.strip()


_SGML_HEAD = re.compile(rb"^\s*(?:<DOCUMENT>\s*)?<TYPE>.*?<TEXT>", re.S | re.I)
_BLOCK_TAGS = ["p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6"]


def html_to_text(content: bytes) -> str:
    """Same conversion as the Part 1 notebook, so cached and new texts look alike."""
    from bs4 import BeautifulSoup

    content = _SGML_HEAD.sub(b"", content[:5000]) + content[5000:]
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "head", "title"]):
        tag.decompose()
    for tag in soup.find_all(["ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    for s in soup.find_all(string=True):
        if "\n" in s or "\r" in s:
            s.replace_with(re.sub(r"[\r\n]+", " ", s))
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_after("\n")
    for tag in soup.find_all(["td", "th"]):
        tag.insert_after(" ")
    return _clean_ws(soup.get_text())


def _doc_text(url: str) -> str:
    low = url.lower()
    if not low.endswith((".htm", ".html", ".txt")):
        return ""
    r = _get(url)
    if r is None:
        return ""
    if low.endswith(".txt"):
        raw = _SGML_HEAD.sub(b"", r.content).decode("utf-8", errors="replace")
        return _clean_ws(re.sub(r"<[^>]+>", " ", raw))[:TEXT_CHARS]
    return html_to_text(r.content)[:TEXT_CHARS]


def _filing_documents(cik: int, accession: str) -> list[dict]:
    from bs4 import BeautifulSoup

    folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
    r = _get(f"{folder}/{accession}-index.html")
    if r is None:
        return []
    soup, docs = BeautifulSoup(r.content, "html.parser"), []
    for tbl in soup.find_all("table", class_="tableFile"):
        if "Document Format Files" not in str(tbl.get("summary") or ""):
            continue
        for tr in tbl.find_all("tr")[1:]:
            tds, a = tr.find_all("td"), tr.find("a")
            if len(tds) < 4 or a is None or not tds[3].get_text(strip=True):
                continue
            href = str(a["href"]).replace("/ix?doc=", "")
            docs.append(
                {
                    "type": tds[3].get_text(strip=True).upper(),
                    "description": tds[1].get_text(strip=True),
                    "url": "https://www.sec.gov" + href if href.startswith("/") else href,
                }
            )
    return docs


def fetch_filing(cik: int, accession: str, out: Path) -> Path:
    """Download one 8-K's EX-99 exhibits into the Part 1 cache format (resumable)."""
    path = out / str(cik) / f"{accession}.json.gz"
    if path.exists():
        return path
    docs = _filing_documents(cik, accession)
    exhibits = [d for d in docs if d["type"].startswith("EX-99")][:2]
    rec = {
        "cik": cik,
        "accession": accession,
        "docs": docs,
        "main_text": "",
        "exhibits": [
            {"type": d["type"], "description": d["description"], "text": _doc_text(d["url"])}
            for d in exhibits
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(rec, fh)
    tmp.replace(path)
    return path


def _find(dirs: list[Path], cik: int, accession: str) -> Path | None:
    for d in dirs:
        p = d / str(cik) / f"{accession}.json.gz"
        if p.exists():
            return p
    return None


def press_release(path: Path) -> tuple[str, str]:
    """(doc_type, text): EX-99.1 if present, else the first EX-99 exhibit, else the 8-K body."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rec = json.load(fh)
    ex = sorted(rec.get("exhibits", []), key=lambda e: (e["type"] != "EX-99.1", e["type"]))
    for e in ex:
        if len(e.get("text", "")) > 500:
            return e["type"], e["text"]
    return "8-K", rec.get("main_text", "")


# ---------------------------------------------------------------- build
def build_press_releases(
    root: str | Path, edgar_dirs: list[str] | None = None, workers: int = 4, download: bool = True
) -> pd.DataFrame:
    root = Path(root)
    extra = [Path(d) for d in (edgar_dirs or [])]
    events = pd.read_parquet(root / "interim" / "earnings_events.parquet")
    events = events[events["session"] != "non_trading_day"]
    pc = pd.read_parquet(root / "raw" / "edgar" / "permno_cik.parquet")
    m = match_filings(events, filings_index(root, extra), pc)
    own = root / "raw" / "edgar" / "filings"
    dirs = [own, *[d / "filings" for d in extra]]
    m["path"] = [_find(dirs, int(c), a) for c, a in zip(m["cik"], m["accession"], strict=True)]
    todo = m[m["path"].isna()]
    log.info(
        "press releases: %d of %d events matched to an 8-K; %d cached, %d to download",
        len(m), len(events), len(m) - len(todo), len(todo),
    )  # fmt: skip
    if download and len(todo):
        with ThreadPoolExecutor(workers) as ex:
            futs = {
                ex.submit(fetch_filing, int(r.cik), r.accession, own): r.Index
                for r in todo.itertuples()
            }
            for i, fut in enumerate(as_completed(futs)):
                try:
                    m.loc[futs[fut], "path"] = fut.result()
                except Exception as e:  # retried on the next run
                    log.warning("EDGAR %s failed: %s", futs[fut], str(e)[:200])
                if i % 200 == 0:
                    log.info("EDGAR filings %d/%d", i, len(todo))
    m = m[m["path"].notna()].copy()
    docs = [press_release(Path(p)) for p in m["path"]]
    m["doc_type"] = [d for d, _ in docs]
    m["text"] = [t for _, t in docs]
    m["n_chars"] = m["text"].str.len()
    m = m[m["n_chars"] > 500].rename(columns={"k8_utc": "accepted_utc"})
    out = m[["event_id", "cik", "accession", "accepted_utc", "doc_type", "n_chars", "text"]]
    out = out.reset_index(drop=True)
    out.to_parquet(root / "interim" / "press_releases.parquet", index=False)
    log.info("press releases written: %d events with text", len(out))
    return out

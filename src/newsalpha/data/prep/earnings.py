"""Earnings-release events: quarterly IBES EPS announcements of S&P 500 firms, timed to the minute.

Inputs under <root>/raw (Drive layout):
    daily_returns.parquet      CRSP daily, Compustat after 2025-12-31  (permno, date, ret, prc, mcap, vol)
    sp500_universe.parquet     point-in-time S&P 500 membership (permno, mbrstartdt, mbrenddt, gvkey)
    fundq.parquet              Compustat quarterly book equity (gvkey, rdq, be)
    edgar/edgar_8k_filings.parquet, edgar/permno_cik.parquet   8-K acceptance times (230P_data_pipeline)
WRDS pulls are cached under raw/wrds_earnings/.

Release time. Three clocks, none perfect:
    IBES anntims    when IBES recorded the announcement (sometimes minutes early or late)
    8-K Item 2.02   EDGAR acceptance, usually a few minutes AFTER the newswire release
    the market      the burst of trades when the wire hits
`release_cand_utc` is the earliest of IBES and a matching 8-K (within 12 h).
`calibrate_release` (after the TAQ pull) moves it to the first minute of the trade
burst within [candidate - 20 min, candidate + 30 min]: a proxy for the newswire
timestamp a live system would receive. Entry is always tau + delay, so nothing
after entry reaches a feature.

Output: interim/earnings_events.parquet, one row per announcement.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from newsalpha.calendar import session_close, sessions_in_range
from newsalpha.data.prep.wrds_conn import connect, sql, sql_list

log = logging.getLogger(__name__)
ET = "America/New_York"
CONSENSUS_MAX_AGE_DAYS = 95
MATCH_8K_HOURS = 12


def _cached(path: Path, build: Callable[[], pd.DataFrame], refresh: bool = False) -> pd.DataFrame:
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))
    return df


# ---------------------------------------------------------------- WRDS pulls
def pull_wrds(
    permnos: list[int], start: pd.Timestamp, end: pd.Timestamp, cache: Path, refresh=False
) -> dict[str, pd.DataFrame]:
    db = None

    def get_db():
        nonlocal db
        if db is None:
            db = connect()
        return db

    lo, hi = (start - pd.Timedelta(days=500)).date(), end.date()
    plist = sql_list(permnos)

    def ibes_link():
        for lib in ("wrdsapps_link_crsp_ibes", "wrdsapps"):
            try:
                return sql(
                    get_db(),
                    f"select ticker, permno, sdate, edate, score from {lib}.ibcrsphist "
                    f"where permno in {plist} and score <= 2",
                )
            except Exception as e:  # older WRDS location
                log.warning("IBES link not in %s: %s", lib, str(e)[:80])
        raise RuntimeError("no IBES-CRSP link table found")

    link = _cached(cache / "ibes_link.parquet", ibes_link, refresh)
    tickers = sql_list(sorted(link["ticker"].dropna().unique()))

    act = _cached(
        cache / "ibes_actuals.parquet",
        lambda: sql(
            get_db(),
            f"select ticker, pends, pdicity, anndats, anntims, value from ibes.actu_epsus "
            f"where ticker in {tickers} and pdicity = 'QTR' and anndats between '{lo}' and '{hi}'",
        ),
        refresh,
    )
    cons = _cached(
        cache / "ibes_consensus.parquet",
        lambda: sql(
            get_db(),
            f"select ticker, statpers, fpedats, numest, medest, meanest, stdev "
            f"from ibes.statsumu_epsus where ticker in {tickers} and fpi = '6' "
            f"and statpers between '{lo}' and '{hi}'",
        ),
        refresh,
    )
    ccm = _cached(
        cache / "ccm_cik.parquet",
        lambda: sql(
            get_db(),
            f"select l.lpermno as permno, c.cik, l.linkdt, l.linkenddt from crsp.ccmxpf_linktable l "
            f"join comp.company c on l.gvkey = c.gvkey where l.lpermno in {plist} "
            f"and l.linktype in ('LU','LC') and l.linkprim in ('P','C') and c.cik is not null",
        ),
        refresh,
    )
    taq = _cached(
        cache / "taq_link.parquet",
        lambda: sql(
            get_db(),
            f"select permno, sym_root, sym_suffix, ticker, min(date) as d0, max(date) as d1 "
            f"from wrdsapps_link_crsp_taqm.taqmclink where permno in {plist} and date >= '{lo}' "
            f"group by permno, sym_root, sym_suffix, ticker",
        ),
        refresh,
    )
    if db is not None:
        db.close()
    return {"ibes_link": link, "act": act, "cons": cons, "ccm": ccm, "taq_link": taq}


# ---------------------------------------------------------------- EDGAR (recent 8-Ks)
def fetch_recent_8k(ciks: list[int], cache: Path, refresh=False) -> pd.DataFrame:
    """8-K acceptance times from each company's EDGAR submissions feed (recent filings)."""

    def build() -> pd.DataFrame:
        ua = os.environ.get("SEC_USER_AGENT", "")
        if "@" not in ua:
            log.warning("SEC_USER_AGENT not set: skipping recent 8-K fetch")
            return pd.DataFrame(columns=["cik", "accepted_utc", "items", "form"])
        s = requests.Session()
        s.headers.update({"User-Agent": ua})
        rows = []
        for i, cik in enumerate(ciks):
            for attempt in range(4):
                try:
                    r = s.get(
                        f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json", timeout=30
                    )
                    if r.status_code == 404:
                        break
                    r.raise_for_status()
                    rec = r.json()["filings"]["recent"]
                    rows.append(
                        pd.DataFrame(
                            {
                                "cik": int(cik),
                                "form": rec["form"],
                                "items": rec.get("items", [""] * len(rec["form"])),
                                "acceptance": rec["acceptanceDateTime"],
                            }
                        )
                    )
                    break
                except (requests.RequestException, KeyError, json.JSONDecodeError):
                    time.sleep(2**attempt)
            time.sleep(0.13)  # SEC fair access: < 10 requests per second
            if i % 100 == 0:
                log.info("EDGAR submissions %d/%d", i, len(ciks))
        if not rows:
            return pd.DataFrame(columns=["cik", "accepted_utc", "items", "form"])
        f = pd.concat(rows, ignore_index=True)
        f = f[f["form"] == "8-K"]
        f["accepted_utc"] = pd.to_datetime(f["acceptance"], utc=True, errors="coerce")
        return f[["cik", "accepted_utc", "items", "form"]]

    return _cached(cache / "edgar_recent_8k.parquet", build, refresh)


# ---------------------------------------------------------------- helpers
def _parse_anntims(t) -> float:
    """IBES time 'HH:MM:SS' -> minutes after midnight ET; '00:00:00' means unknown."""
    if not isinstance(t, str) or t.strip() in ("", "00:00:00"):
        return np.nan
    h, m, *_ = (int(x) for x in t.split(":"))
    return float(h * 60 + m)


def _cik_map(raw: Path, ccm: pd.DataFrame) -> pd.DataFrame:
    p = raw / "edgar" / "permno_cik.parquet"
    own = (
        pd.read_parquet(p)[["permno", "cik"]]
        if p.exists()
        else pd.DataFrame(columns=["permno", "cik"])
    )
    c = ccm.sort_values("linkenddt").groupby("permno").tail(1)[["permno", "cik"]]
    m = pd.concat([own, c], ignore_index=True)
    m["cik"] = pd.to_numeric(m["cik"], errors="coerce")
    return m.dropna().astype({"permno": int, "cik": int}).drop_duplicates()


def _taq_symbols(ev: pd.DataFrame, taq_link: pd.DataFrame, raw: Path) -> pd.DataFrame:
    """TAQ (root, suffix) on the announcement date. WRDS's CRSP-TAQ link ends 2024-12-31;
    later events use the call-file symbol (point-in-time ticker) when it differs."""
    tl = taq_link.copy()
    tl["d0"], tl["d1"] = pd.to_datetime(tl["d0"]), pd.to_datetime(tl["d1"])
    tl["sym_suffix"] = tl["sym_suffix"].where(tl["sym_suffix"].notna(), None)
    learned = (
        tl.dropna(subset=["ticker"]).drop_duplicates("ticker", keep="last").set_index("ticker")
    )
    out = ev[["event_id", "permno", "anndats"]].copy()
    root: list[str | None] = []
    suffix: list[str | None] = []
    calls_p = raw / "call_symbols.parquet"
    calls = pd.read_parquet(calls_p)[["permno", "day0", "symbol"]] if calls_p.exists() else None
    for r in out.itertuples():
        cand = tl[(tl["permno"] == r.permno) & (tl["d0"] <= r.anndats)]
        exact = cand[cand["d1"] >= r.anndats - pd.Timedelta(days=10)]
        pick = exact if len(exact) else cand
        if not len(pick):  # not in WRDS's CRSP-TAQ link: resolved later against TAQ itself
            root.append(None)
            suffix.append(None)
            continue
        best = pick.sort_values("d1").iloc[-1]
        rt, sf = best["sym_root"], best["sym_suffix"]
        if not len(exact) and calls is not None:  # after the link ends: check for a ticker change
            c = calls[
                (calls["permno"] == r.permno) & (calls["day0"] <= r.anndats + pd.Timedelta(days=5))
            ]
            if len(c):
                sym = str(c.sort_values("day0")["symbol"].iloc[-1])
                if sym != best["ticker"]:
                    if "." in sym:
                        rt, sf = sym.split(".", 1)
                    elif sym in learned.index:
                        rt, sf = learned.loc[sym, "sym_root"], learned.loc[sym, "sym_suffix"]
                    else:
                        rt, sf = sym, None
        root.append(rt)
        suffix.append(sf if isinstance(sf, str) and sf else None)
    out["sym_root"], out["sym_suffix"] = root, suffix
    out["symbol"] = [
        None if r is None else (r if s is None else f"{r}.{s}")
        for r, s in zip(root, suffix, strict=True)
    ]
    return out[["event_id", "sym_root", "sym_suffix", "symbol"]]


def _resolve_unlinked(m: pd.DataFrame, raw: Path, cache: Path, refresh=False) -> pd.DataFrame:
    """Permnos missing from WRDS's CRSP-TAQ link: try the point-in-time call-file ticker as
    (root) and, for five-letter class tickers like GOOGL, as (root[:-1], suffix) in TAQ."""
    todo = m[m["symbol"].isna()]
    calls_p = raw / "call_symbols.parquet"
    if todo.empty or not calls_p.exists():
        return m
    calls = pd.read_parquet(calls_p)[["permno", "symbol"]].drop_duplicates()

    def build() -> pd.DataFrame:
        db, rows = connect(), []
        for permno, g in todo.groupby("permno"):
            syms = calls.loc[calls["permno"] == permno, "symbol"].astype(str).unique()
            day = g["anndats"].iloc[len(g) // 2]
            sess = sessions_in_range(day - pd.Timedelta(days=7), day)[-1]
            tab = f"taqm_{sess.year}.complete_nbbo_{sess:%Y%m%d}"
            for sym in syms:
                cands = [(sym.split(".")[0], sym.split(".")[1])] if "." in sym else [(sym, None)]
                if "." not in sym and len(sym) == 5:
                    cands.append((sym[:4], sym[4]))
                for rt, sf in cands:
                    cond = "sym_suffix is null" if sf is None else f"sym_suffix = '{sf}'"
                    q = f"select 1 as x from {tab} where sym_root = '{rt}' and {cond} and time_m < '10:00' limit 1"
                    try:
                        hit = len(sql(db, q)) > 0
                    except Exception:
                        hit = False
                    if hit:
                        rows.append(
                            {"permno": permno, "symbol_hint": sym, "sym_root": rt, "sym_suffix": sf}
                        )
                        break
        db.close()
        return pd.DataFrame(rows, columns=["permno", "symbol_hint", "sym_root", "sym_suffix"])

    res = _cached(cache / "taq_resolved.parquet", build, refresh)
    enc = {r.symbol_hint: (r.sym_root, r.sym_suffix) for r in res.itertuples()}
    dated = pd.read_parquet(calls_p)[["permno", "day0", "symbol"]].astype({"symbol": str})
    for i in todo.index:
        c = dated[dated["permno"] == m.at[i, "permno"]]
        if c.empty:
            continue
        near = c.iloc[(c["day0"] - m.at[i, "anndats"]).abs().argsort()[:1]]["symbol"].iloc[0]
        if near in enc:  # the point-in-time ticker nearest to this announcement
            rt, sf = enc[near]
            sf = sf if isinstance(sf, str) and sf else None
            m.at[i, "sym_root"], m.at[i, "sym_suffix"] = rt, sf
            m.at[i, "symbol"] = rt if sf is None else f"{rt}.{sf}"
    return m


def _daily_features(ev: pd.DataFrame, dr: pd.DataFrame) -> pd.DataFrame:
    """Firm characteristics as of the last close BEFORE the release (pre_day)."""
    d = dr.sort_values(["permno", "date"]).copy()
    d["lr"] = np.log1p(d["ret"].astype(float).fillna(0.0))
    g = d.groupby("permno")["lr"]
    d["cs"] = g.cumsum()
    d["ret_21d"] = np.expm1(d["cs"] - d.groupby("permno")["cs"].shift(21))
    d["mom_12_1"] = np.expm1(
        d.groupby("permno")["cs"].shift(21) - d.groupby("permno")["cs"].shift(252)
    )
    d["price_pre"] = d["prc"].astype(float).abs()
    d["mcap_pre"] = d["mcap"].astype(float)
    keep = d[["permno", "date", "price_pre", "mcap_pre", "ret_21d", "mom_12_1"]]
    e = ev[["event_id", "permno", "pre_day"]].sort_values("pre_day")
    m = pd.merge_asof(
        e, keep.sort_values("date"), left_on="pre_day", right_on="date", by="permno",
        direction="backward", tolerance=pd.Timedelta(days=7),
    )  # fmt: skip
    return m.drop(columns=["date", "permno", "pre_day"])


def _book_to_market(ev: pd.DataFrame, raw: Path) -> pd.Series:
    fq_p, sp_p = raw / "fundq.parquet", raw / "sp500_universe.parquet"
    if not (fq_p.exists() and sp_p.exists()):
        return pd.Series(np.nan, index=ev.index)
    fq = pd.read_parquet(fq_p)[["gvkey", "rdq", "be"]].dropna()
    gv = pd.read_parquet(sp_p)[["permno", "gvkey"]].drop_duplicates("permno")
    e = ev[["event_id", "permno", "release_cand_utc", "mcap_pre"]].merge(
        gv, on="permno", how="left"
    )
    e["t"] = e["release_cand_utc"].dt.tz_convert(None).dt.normalize()
    fq = fq.assign(rdq=pd.to_datetime(fq["rdq"]) + pd.Timedelta(days=1))  # usable the day after
    m = pd.merge_asof(
        e.dropna(subset=["gvkey"]).sort_values("t"), fq.sort_values("rdq"),
        left_on="t", right_on="rdq", by="gvkey", direction="backward",
        tolerance=pd.Timedelta(days=200),
    )  # fmt: skip
    bm = (m["be"] / m["mcap_pre"]).where(m["be"] > 0)
    return ev[["event_id"]].merge(m.assign(bm=bm)[["event_id", "bm"]], how="left")["bm"].values


# ---------------------------------------------------------------- main builder
def build_earnings_events(root: str | Path, start: str, end: str, refresh=False) -> pd.DataFrame:
    root = Path(root)
    raw, cache = root / "raw", root / "raw" / "wrds_earnings"
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    dr = pd.read_parquet(raw / "daily_returns.parquet")
    sp = pd.read_parquet(raw / "sp500_universe.parquet")
    permnos = sorted(set(dr["permno"].unique()) & set(sp["permno"].unique()))
    w = pull_wrds(permnos, start_ts, end_ts, cache, refresh)

    # 1. IBES actuals -> permno (date-valid link, best score)
    act = w["act"].dropna(subset=["value", "anndats"]).copy()
    for c in ("pends", "anndats"):
        act[c] = pd.to_datetime(act[c])
    link = w["ibes_link"].assign(
        sdate=lambda x: pd.to_datetime(x["sdate"]),
        edate=lambda x: pd.to_datetime(x["edate"]),
        permno=lambda x: x["permno"].astype(int),
    )
    # the link table's vintage ends at its last update: links still open then stay open
    link.loc[link["edate"] >= link["edate"].max(), "edate"] = pd.Timestamp("2100-01-01")
    dr = dr.assign(
        permno=dr["permno"].astype(int), date=pd.to_datetime(dr["date"]).astype("datetime64[ns]")
    )
    a = act.merge(link, on="ticker")
    a = a[(a["anndats"] >= a["sdate"]) & (a["anndats"] <= a["edate"])]
    a = a.sort_values("score").drop_duplicates(["permno", "pends"])

    # 2. seasonal lag (same fiscal quarter, prior year) for the SRW surprise
    lag = a[["permno", "pends", "value"]].rename(columns={"value": "actual_lag4"})
    lag["pends"] = lag["pends"] + pd.DateOffset(years=1)
    a = pd.merge_asof(
        a.sort_values("pends"), lag.sort_values("pends"), on="pends", by="permno",
        direction="nearest", tolerance=pd.Timedelta(days=20),
    )  # fmt: skip

    # 3. sample window and point-in-time S&P 500 membership
    a = a[(a["anndats"] >= start_ts) & (a["anndats"] <= end_ts)]
    sp = sp.assign(
        mbrstartdt=pd.to_datetime(sp["mbrstartdt"]), mbrenddt=pd.to_datetime(sp["mbrenddt"])
    )
    mem = (
        a[["permno", "anndats"]]
        .reset_index()
        .merge(sp[["permno", "mbrstartdt", "mbrenddt"]], on="permno")
    )
    ok = mem[(mem["anndats"] >= mem["mbrstartdt"]) & (mem["anndats"] <= mem["mbrenddt"])]["index"]
    a = a.loc[a.index.isin(ok)].rename(columns={"value": "actual"})

    # 4. consensus: latest statistical period before the announcement, for this fiscal period
    cons = w["cons"].dropna(subset=["medest"]).copy()
    cons["statpers"], cons["fpedats"] = (
        pd.to_datetime(cons["statpers"]),
        pd.to_datetime(cons["fpedats"]),
    )
    a["cons_cut"] = a["anndats"] - pd.Timedelta(days=1)
    m = pd.merge_asof(
        a.sort_values("cons_cut"),
        cons.rename(columns={"fpedats": "pends"}).sort_values("statpers"),
        left_on="cons_cut", right_on="statpers", by=["ticker", "pends"], direction="backward",
        tolerance=pd.Timedelta(days=CONSENSUS_MAX_AGE_DAYS),
    )  # fmt: skip

    # 5. release clocks: IBES time and a matching 8-K Item 2.02
    m["ibes_min"] = m["anntims"].map(_parse_anntims)
    m["ibes_utc"] = (
        (m["anndats"] + pd.to_timedelta(m["ibes_min"], unit="m")).dt.tz_localize(ET, nonexistent="shift_forward", ambiguous="NaT").dt.tz_convert("UTC")
    )  # fmt: skip
    ciks = _cik_map(raw, w["ccm"])
    own = pd.read_parquet(raw / "edgar" / "edgar_8k_filings.parquet")[
        ["cik", "accepted_utc", "items"]
    ]
    recent = fetch_recent_8k(sorted(ciks["cik"].unique()), cache, refresh)
    k8 = pd.concat([own, recent[["cik", "accepted_utc", "items"]]], ignore_index=True)
    k8 = k8[k8["items"].astype(str).str.contains("2.02", regex=False)].dropna(
        subset=["accepted_utc"]
    )
    k8["cik"] = pd.to_numeric(k8["cik"], errors="coerce")
    k8 = k8.merge(ciks, on="cik").drop_duplicates(["permno", "accepted_utc"])
    k8["accepted_utc"] = pd.to_datetime(k8["accepted_utc"], utc=True)
    m["event_id"] = m["permno"].astype(int).astype(str) + "_" + m["anndats"].dt.strftime("%Y%m%d")
    m = m.drop_duplicates("event_id")
    pair = m[["event_id", "permno", "anndats", "ibes_utc"]].merge(
        k8[["permno", "accepted_utc"]], on="permno"
    )
    anchor = pair["ibes_utc"].fillna(
        (pair["anndats"] + pd.Timedelta(hours=12)).dt.tz_localize(ET).dt.tz_convert("UTC")
    )
    pair["gap_h"] = (pair["accepted_utc"] - anchor).dt.total_seconds().abs() / 3600
    pair = pair[pair["gap_h"] <= MATCH_8K_HOURS].sort_values("gap_h").drop_duplicates("event_id")
    m = m.merge(
        pair[["event_id", "accepted_utc"]].rename(columns={"accepted_utc": "k8_utc"}),
        on="event_id",
        how="left",
    )
    m["release_cand_utc"] = m[["ibes_utc", "k8_utc"]].min(axis=1)
    m["release_src"] = np.select(
        [m["ibes_utc"].notna() & m["k8_utc"].notna(), m["ibes_utc"].notna(), m["k8_utc"].notna()],
        ["ibes+8k", "ibes", "8k"], "none",
    )  # fmt: skip
    m = m.dropna(subset=["release_cand_utc"]).copy()

    # 6. session and the last close before the release
    loc = m["release_cand_utc"].dt.tz_convert(ET)
    mins = loc.dt.hour * 60 + loc.dt.minute
    sessions = sessions_in_range(start_ts - pd.Timedelta(days=10), end_ts + pd.Timedelta(days=10))
    is_session = loc.dt.tz_localize(None).dt.normalize().isin(sessions)
    m["session"] = np.select(
        [~is_session, mins < 570, mins >= 960], ["non_trading_day", "pre_open", "after_close"], "intraday"
    )  # fmt: skip
    closes = pd.DatetimeIndex([session_close(s) for s in sessions])
    pos = closes.searchsorted(m["release_cand_utc"].to_numpy(), side="right") - 1
    m["pre_day"] = sessions[pos]

    # 7. surprises (numbers from IBES, never from text) and pre-release characteristics
    m = m.merge(_daily_features(m, dr), on="event_id", how="left")
    m["surprise"] = m["actual"] - m["medest"]
    m["sue_std"] = (m["surprise"] / m["stdev"]).where(m["stdev"] > 0)
    m["sue_price"] = m["surprise"] / m["price_pre"]
    m["sue_srw"] = (m["actual"] - m["actual_lag4"]) / m["price_pre"]
    m["disp"] = (m["stdev"] / m["price_pre"]).where(m["stdev"].notna())
    m["log_numest"] = np.log1p(m["numest"])
    m["log_mcap"] = np.log(m["mcap_pre"].where(m["mcap_pre"] > 0))
    m["bm"] = _book_to_market(m, raw)

    # 8. TAQ symbol on the date
    m = m.merge(_taq_symbols(m, w["taq_link"], raw), on="event_id", how="left")
    m = _resolve_unlinked(m, raw, cache, refresh)
    log.info("events without a TAQ symbol (dropped): %d", m["symbol"].isna().sum())
    m = m.dropna(subset=["symbol"])
    cols = [
        "event_id", "permno", "ticker", "symbol", "sym_root", "sym_suffix", "pends", "anndats",
        "release_cand_utc", "release_src", "ibes_utc", "k8_utc", "session", "pre_day",
        "actual", "medest", "meanest", "stdev", "numest", "statpers", "actual_lag4",
        "surprise", "sue_std", "sue_price", "sue_srw", "disp", "log_numest",
        "price_pre", "log_mcap", "bm", "ret_21d", "mom_12_1",
    ]  # fmt: skip
    out = m[cols].sort_values("release_cand_utc").reset_index(drop=True)
    p = root / "interim" / "earnings_events.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p, index=False)
    log.info("earnings events: %d (%s)", len(out), out["session"].value_counts().to_dict())
    return out


# ---------------------------------------------------------------- calibration
def calibrate_release(
    events: pd.DataFrame,
    trades_n: pd.DataFrame,
    before: int = 20,
    after: int = 30,
    mult: float = 5.0,
    floor: float = 10.0,
    look: int = 10,
    min_base: int = 3,
) -> pd.DataFrame:
    """Move each pre-open / after-close candidate to the first minute of its trade burst.

    trades_n: (symbol, minute_utc, n) trade counts per minute from the TAQ pull. Searching
    [candidate - before, candidate + after], a minute is the release if
        n >= max(floor, mult x mean n over the previous `look` extended-hours minutes)
    and at least 1 of the next 2 minutes stays above half that threshold (a sustained
    burst, not one block print). Minutes with no trades count as 0. Only extended-hours
    minutes are searched or used as baseline (never the open or the closing cross), and a
    minute needs `min_base` baseline minutes, so 16:01-16:03 are never picked on the
    cross's spill-over. Trades, not NBBO updates: pre-market quote bursts without trades
    (a venue starting to quote) are common and are not news. No burst -> keep the candidate.
    Look-ahead: the check reads minute bars t, t+1, t+2 (t = burst minute), all finished by
    t+3 = tau + 2 = the earliest entry (tau = t + 1), so even a 2-minute entry sees no
    trade count from after its own entry.
    """
    n = trades_n.set_index(["symbol", "minute_utc"])["n"].sort_index()
    have = set(n.index.get_level_values(0))
    rel, shift = [], []
    for r in events.itertuples():
        cand = r.release_cand_utc.floor("min")
        found = None
        if r.session in ("pre_open", "after_close") and r.symbol in have:
            grid = pd.date_range(
                cand - pd.Timedelta(minutes=before + look),
                cand + pd.Timedelta(minutes=after + 2),
                freq="min",
            )
            loc = grid.tz_convert(ET)
            hm = np.asarray(loc.hour * 60 + loc.minute)
            ext = (hm < 570) if r.session == "pre_open" else (hm >= 961)
            v = n.loc[r.symbol].reindex(grid).fillna(0.0).to_numpy()
            for i in range(look, look + before + after + 1):
                if not ext[i]:
                    continue
                prev = v[i - look : i][ext[i - look : i]]
                if len(prev) < min_base:
                    continue
                thr = max(floor, mult * prev.mean())
                if v[i] >= thr and (v[i + 1 : i + 3] >= thr / 2).any():
                    found = grid[i]
                    break
        if found is None:
            rel.append(r.release_cand_utc)
            shift.append(np.nan)
        else:
            rel.append(found)
            shift.append((found - cand).total_seconds() / 60)
    out = events.copy()
    out["release_utc"] = pd.to_datetime(rel, utc=True)
    out["calib_shift_min"] = shift
    return out

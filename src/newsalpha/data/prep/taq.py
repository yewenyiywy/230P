"""TAQ (WRDS, millisecond) NBBO and trades, cut to the minutes the study needs.

For every event we request, per symbol and for the hedge ETF:
    release window   [candidate - 60 min, candidate + 95 min], inside 04:00-20:00 ET
                     (covers the pre-news baseline, release calibration and every entry delay)
    exit windows     t0 open [09:25, 09:36) and the last 10 minutes before each exit close

Output, one file per date (resumable), under <root>/raw/taq/:
    nbbo/date=YYYY-MM-DD.parquet    last NBBO of each minute + number of quote updates
    trades/date=YYYY-MM-DD.parquet  consolidated minute bars from all trades (incl. extended hours)

`load_quotes` / `load_bars` return the QUOTES / MINUTE_BARS contracts:
quotes are stamped at the END of their minute, bars at the START.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from newsalpha.calendar import add_sessions, event_time, session_close, session_open
from newsalpha.data.prep.wrds_conn import connect, sql

log = logging.getLogger(__name__)
ET = "America/New_York"
PRE_MIN, POST_MIN = 60, 95
EXIT_OFFSETS = (0, 1, 3, 5)
CHUNK = 60  # windows per SQL statement


def _et(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert(ET)


def build_requests(events: pd.DataFrame, benchmark: str = "SPY") -> pd.DataFrame:
    """(date, symbol, root, suffix, start, end) windows in ET clock time, merged per symbol."""
    rows = []
    for r in events.itertuples():
        et = event_time(r.release_cand_utc, extended_hours=True)
        t0 = et.session
        c = _et(r.release_cand_utc)
        day = c.normalize()
        lo = max(c - pd.Timedelta(minutes=PRE_MIN), day + pd.Timedelta(hours=4))
        hi = min(c + pd.Timedelta(minutes=POST_MIN), day + pd.Timedelta(hours=20))
        if lo < hi:
            rows.append((day.date(), r.symbol, lo, hi))
        o = _et(session_open(t0))
        rows.append((o.date(), r.symbol, o - pd.Timedelta(minutes=5), o + pd.Timedelta(minutes=6)))
        for k in EXIT_OFFSETS:
            cl = _et(session_close(add_sessions(t0, k)))
            rows.append((cl.date(), r.symbol, cl - pd.Timedelta(minutes=10), cl))
    req = pd.DataFrame(rows, columns=["date", "symbol", "start", "end"])
    bench = req.assign(symbol=benchmark)
    req = pd.concat([req, bench], ignore_index=True)
    req["start"] = req["start"].map(lambda t: t.strftime("%H:%M"))
    req["end"] = req["end"].map(lambda t: t.strftime("%H:%M"))
    return _merge_windows(req)


def _merge_windows(req: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (d, s), g in req.sort_values(["date", "symbol", "start"]).groupby(["date", "symbol"]):
        cur_s, cur_e = None, None
        for a, b in zip(g["start"], g["end"], strict=True):
            if cur_s is None:
                cur_s, cur_e = a, b
            elif a <= cur_e:
                cur_e = max(cur_e, b)
            else:
                out.append((d, s, cur_s, cur_e))
                cur_s, cur_e = a, b
        out.append((d, s, cur_s, cur_e))
    m = pd.DataFrame(out, columns=["date", "symbol", "start", "end"])
    parts = m["symbol"].str.split(".", n=1, expand=True)
    m["root"] = parts[0]
    m["suffix"] = parts[1] if parts.shape[1] > 1 else None
    return m


def _where(g: pd.DataFrame) -> str:
    conds = []
    for r in g.itertuples():
        suf = (
            "sym_suffix is null" if not isinstance(r.suffix, str) else f"sym_suffix = '{r.suffix}'"
        )
        conds.append(
            f"(sym_root = '{r.root}' and {suf} and time_m >= '{r.start}' and time_m < '{r.end}')"
        )
    return " or ".join(conds)


NBBO_SQL = """select sym_root, sym_suffix, date_trunc('minute', time_m)::time as m,
  (array_agg(best_bid order by time_m desc))[1] as bid, (array_agg(best_ask order by time_m desc))[1] as ask,
  (array_agg(best_bidsizeshares order by time_m desc))[1] as bid_size,
  (array_agg(best_asksizeshares order by time_m desc))[1] as ask_size, count(*) as n_quotes
from {tab} where ({cond}) and best_bid > 0 and best_ask > best_bid and best_ask < 1.2 * best_bid
group by 1, 2, 3"""

TRADES_SQL = """select sym_root, sym_suffix, date_trunc('minute', time_m)::time as m,
  (array_agg(price order by time_m))[1] as open, max(price) as high, min(price) as low,
  (array_agg(price order by time_m desc))[1] as close, sum(size) as volume,
  sum(price * size) as dollar_vol, count(*) as n_trades
from {tab} where ({cond}) and tr_corr = '00' and price > 0
group by 1, 2, 3"""

_local = threading.local()


def _db():
    if getattr(_local, "db", None) is None:
        _local.db = connect()
    return _local.db


def _pull_date(d, g: pd.DataFrame, out: Path) -> str:
    ds = pd.Timestamp(d)
    f_nbbo = out / "nbbo" / f"date={ds:%Y-%m-%d}.parquet"
    f_tr = out / "trades" / f"date={ds:%Y-%m-%d}.parquet"
    if f_nbbo.exists() and f_tr.exists():
        return "cached"
    lib = f"taqm_{ds.year}"
    res = {}
    for kind, tpl, tab in (
        ("nbbo", NBBO_SQL, f"{lib}.complete_nbbo_{ds:%Y%m%d}"),
        ("trades", TRADES_SQL, f"{lib}.ctm_{ds:%Y%m%d}"),
    ):
        parts = []
        for i in range(0, len(g), CHUNK):
            q = tpl.format(tab=tab, cond=_where(g.iloc[i : i + CHUNK]))
            try:
                parts.append(sql(_db(), q))
            except Exception as e:
                msg = str(e)
                if "does not exist" in msg:
                    log.warning("no TAQ table %s", tab)
                    return "missing"
                _local.db = None  # reconnect next time
                raise
        res[kind] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    for kind, f in (("nbbo", f_nbbo), ("trades", f_tr)):
        f.parent.mkdir(parents=True, exist_ok=True)
        df = res[kind].assign(date=ds)
        df["m"] = df["m"].astype(str)
        tmp = f.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(f)
    return "ok"


def pull(requests: pd.DataFrame, out: str | Path, workers: int = 3) -> dict[str, int]:
    """Resumable: dates already on disk are skipped. Failed dates are retried on the next call."""
    out = Path(out)
    status: dict[str, int] = {}
    groups = list(requests.groupby("date"))
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_pull_date, d, g, out): d for d, g in groups}
        for i, fut in enumerate(as_completed(futs)):
            try:
                s = fut.result()
            except Exception as e:
                log.warning("TAQ %s failed: %s", futs[fut], str(e)[:200])
                s = "failed"
            status[s] = status.get(s, 0) + 1
            if i % 50 == 0:
                log.info("TAQ dates %d/%d %s", i, len(groups), status)
    return status


# ---------------------------------------------------------------- loading
def _symbol(df: pd.DataFrame) -> pd.Series:
    suf = df["sym_suffix"].where(df["sym_suffix"].notna() & (df["sym_suffix"].astype(str) != ""))
    return np.where(
        suf.isna(), df["sym_root"].astype(str), df["sym_root"].astype(str) + "." + suf.astype(str)
    )


def _minute_utc(df: pd.DataFrame) -> pd.Series:
    local = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d") + " " + df["m"].str.slice(0, 8)
    return pd.to_datetime(local).dt.tz_localize(ET).dt.tz_convert("UTC")


def _read(out: Path, kind: str) -> pd.DataFrame:
    files = sorted((out / kind).glob("date=*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_quotes(out: str | Path) -> pd.DataFrame:
    """QUOTES contract (+ n_quotes): stamped at the END of the minute they summarise."""
    q = _read(Path(out), "nbbo")
    if q.empty:
        return q
    q["symbol"] = _symbol(q)
    q["ts"] = _minute_utc(q) + pd.Timedelta(minutes=1)
    cols = ["symbol", "ts", "bid", "ask", "bid_size", "ask_size", "n_quotes"]
    q = q[cols].astype({c: "float64" for c in cols[2:]})
    return q.sort_values(["symbol", "ts"]).drop_duplicates(["symbol", "ts"]).reset_index(drop=True)


def load_bars(out: str | Path) -> pd.DataFrame:
    """MINUTE_BARS contract (+ dollar_vol, n_trades): stamped at the START of the minute."""
    b = _read(Path(out), "trades")
    if b.empty:
        return b
    b["symbol"] = _symbol(b)
    b["ts"] = _minute_utc(b)
    cols = ["symbol", "ts", "open", "high", "low", "close", "volume", "dollar_vol", "n_trades"]
    b = b[cols].astype({c: "float64" for c in cols[2:]})
    return b.sort_values(["symbol", "ts"]).drop_duplicates(["symbol", "ts"]).reset_index(drop=True)


def trade_counts(bars: pd.DataFrame) -> pd.DataFrame:
    """(symbol, minute_utc = minute START, n = number of trades) for release calibration."""
    return bars.rename(columns={"ts": "minute_utc", "n_trades": "n"})[["symbol", "minute_utc", "n"]]

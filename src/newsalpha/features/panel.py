"""Build the PANEL: one row per (event, entry delay d, holding horizon).

Timing (plan, alignment rules 2-6), with p0 = tau - 1 min (last quote before the news):

    features  use data stamped <= entry_ts = tau + d     (quotes)  or prior sessions only (daily stats)
    target    log mid(exit)/mid(entry) minus the same for the hedge ETF
    executable prices (entry/exit bid/ask) are carried for the backtest

Rows whose entry would be at or after the t0 close are dropped. With
`align.extended_hours`, tau can sit in the pre-market or after-hours session, so the
entry (tau + d) is an extended-hours trade; `max_entry_spread_bps` / `max_quote_age_min`
then drop rows with no live market at entry. Event-level features known before the
news (surprises, firm characteristics) come in through `event_features`.
The no-look-ahead property is enforced by tests/test_leakage.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from newsalpha.align import QuoteBook
from newsalpha.calendar import horizon_exit, session_close, session_open
from newsalpha.config import RunConfig
from newsalpha.extraction.schema import OPTIONAL_TEXT_FIELDS
from newsalpha.schemas import EXTRACTIONS, PANEL_ID_COLS, PANEL_LABEL_COLS, validate

HORIZON_DAYS = {"open_t0": 0, "close_t0": 0, "t1": 1, "t3": 3, "t5": 5}
# event-level columns that are read from the text (`data.event_feature_files`): Loughran-McDonald
# tone, LLM probes, guidance phrases, "record". They obey the text clock like TEXT_FEATURES.
TEXT_EVENT_PREFIXES = ("lm_", "llm_", "g_", "w_")
TEXT_FEATURES = [
    "direction",
    "magnitude",
    "confidence",
    "eps_surprise",
    "rev_surprise",
    "rating_change",
    "target_change",
    "guidance_change",
    "is_earnings",
    "is_analyst",
    "is_guidance",
]


def daily_stats(bars: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Per symbol and session: stats from PRIOR sessions only (shifted by one).

    Daily bars may carry their own `ret` (split-adjusted, e.g. CRSP) and `dollar_vol`;
    otherwise both are derived from close and volume."""
    b = bars.copy()
    b["session_date"] = (
        b["ts"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    )
    if "dollar_vol" not in b:
        b["dollar_vol"] = b["close"] * b["volume"]
    agg: dict[str, tuple[str, Any]] = {
        "close": ("close", "last"),
        "volume": ("volume", "sum"),
        "dollar_vol": ("dollar_vol", "sum"),
    }
    if "ret" in b:
        agg["lret"] = ("ret", lambda r: np.log1p(r).sum())
    d = (
        b.groupby(["symbol", "session_date"])
        .agg(**agg)
        .reset_index()
        .sort_values(["symbol", "session_date"])
    )
    g = d.groupby("symbol")
    d["ret"] = d["lret"] if "lret" in d else g["close"].transform(lambda s: np.log(s).diff())
    d["sigma_daily"] = g["ret"].transform(lambda s: s.rolling(window, min_periods=5).std().shift(1))
    d["adv_usd"] = g["dollar_vol"].transform(
        lambda s: s.rolling(window, min_periods=5).mean().shift(1)
    )
    d["minute_volume"] = g["volume"].transform(
        lambda s: (s.rolling(window, min_periods=5).mean() / 390).shift(1)
    )
    d["mom_5d"] = d.groupby("symbol")["ret"].transform(lambda s: s.rolling(5).sum().shift(1))
    return d[["symbol", "session_date", "sigma_daily", "adv_usd", "minute_volume", "mom_5d"]]


def daily_spreads(quotes: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Median closing spread (bps) over PRIOR sessions: the ex-ante exit-cost estimate.

    Only regular-session quotes count (09:31-16:00 ET), so a day whose last quote is an
    after-hours one (wide spreads) does not inflate the estimate of a regular-hours exit."""
    q = quotes.reset_index(drop=True)
    local = q["ts"].dt.tz_convert("America/New_York")
    hm = local.dt.hour * 60 + local.dt.minute
    regular = ((hm >= 9 * 60 + 31) & (hm <= 16 * 60)).to_numpy()
    q = q[regular].copy()
    q["session_date"] = local[regular].dt.tz_localize(None).dt.normalize().to_numpy()
    q["spread_bps"] = (q["ask"] - q["bid"]) / ((q["ask"] + q["bid"]) / 2) * 1e4
    d = q.groupby(["symbol", "session_date"])["spread_bps"].last().reset_index()
    d = d.sort_values(["symbol", "session_date"])
    d["avg_exit_spread_bps"] = d.groupby("symbol")["spread_bps"].transform(
        lambda s: s.rolling(window, min_periods=3).median().shift(1)
    )
    return d[["symbol", "session_date", "avg_exit_spread_bps"]]


def _volume_since(
    bars_sym: pd.DataFrame, start: pd.Series, end: pd.Series, col: str = "volume"
) -> np.ndarray:
    ts = bars_sym["ts"].dt.tz_convert(None).to_numpy().astype("datetime64[ns]")
    cum = np.r_[0.0, np.cumsum(bars_sym[col].fillna(0).to_numpy(dtype=float))]
    s = np.searchsorted(
        ts, start.dt.tz_convert(None).to_numpy().astype("datetime64[ns]"), side="left"
    )
    e = np.searchsorted(
        ts, end.dt.tz_convert(None).to_numpy().astype("datetime64[ns]"), side="left"
    )
    return cum[e] - cum[s]  # bars with start <= ts < end, i.e. fully finished before entry


def session_closes(bars: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """symbol -> (session dates, last close of each session), sorted."""
    b = bars[["symbol", "ts", "close"]].copy()
    b["session_date"] = (
        b["ts"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    )
    d = b.sort_values("ts").groupby(["symbol", "session_date"])["close"].last().reset_index()
    return {
        s: (g["session_date"].to_numpy("datetime64[ns]"), g["close"].to_numpy(dtype=float))
        for s, g in d.groupby("symbol")
    }


def rule201_flag(
    entry_ts: pd.Series,
    closes: tuple[np.ndarray, np.ndarray] | None,
    bars_sym: pd.DataFrame | None,
) -> np.ndarray:
    """1 where SEC Rule 201 (short-sale circuit breaker) is on at entry.

    The rule (SEC Rule 201 FAQ): only REGULAR-hours trades >= 10% below the prior session's
    close trigger it; once triggered it binds for the rest of that day and the whole next
    trading day, extended hours included. So an entry is restricted when
        the previous session triggered                 (carry-over; any time of day)
        its own session triggered before the entry     (regular hours, or after that close)
    Extended-hours prices never trigger it.

    Approximation: the data have no daily low, so a session counts as triggered when its
    close is >= 10% below the prior close (dips that recover by the close are missed, i.e.
    restrictions are undercounted). For an entry inside regular hours, minute-bar closes of
    that session finished before the entry also count. Uses data known at entry only."""
    n = len(entry_ts)
    if closes is None or n == 0:
        return np.zeros(n)
    dates, cl = closes
    trig = np.zeros(len(cl), dtype=bool)
    trig[1:] = cl[1:] <= 0.9 * cl[:-1]
    day = (entry_ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()).to_numpy(
        "datetime64[ns]"
    )
    i = np.searchsorted(dates, day, side="left")  # entry's own session, if it is one
    own = (i < len(dates)) & (dates[np.clip(i, 0, len(dates) - 1)] == day)
    prev = i - 1  # last session strictly before the entry's day
    flag = (prev >= 0) & trig[np.clip(prev, 0, None)]

    entry_utc = entry_ts.dt.tz_convert("UTC")
    opens = pd.Series(pd.NaT, index=entry_ts.index, dtype="datetime64[ns, UTC]")
    shuts = opens.copy()
    for d in pd.unique(day[own]):
        m = own & (day == d)
        s = pd.Timestamp(d)
        opens[m], shuts[m] = session_open(s), session_close(s)
    after_close = own & (entry_utc >= shuts).to_numpy()
    flag |= after_close & trig[np.clip(i, 0, len(cl) - 1)]

    in_rth = own & (entry_utc > opens).to_numpy() & ~after_close
    if bars_sym is not None and len(bars_sym) and in_rth.any():
        ts = bars_sym["ts"].dt.tz_convert(None).to_numpy().astype("datetime64[ns]")
        px = bars_sym["close"].to_numpy(dtype=float)
        a = np.searchsorted(ts, opens.dt.tz_convert(None).to_numpy().astype("datetime64[ns]"))
        b = np.searchsorted(ts, entry_utc.dt.tz_convert(None).to_numpy().astype("datetime64[ns]"))
        for k in np.flatnonzero(in_rth & (prev >= 0)):  # bars finished before the entry
            if b[k] > a[k] and np.nanmin(px[a[k] : b[k]]) <= 0.9 * cl[prev[k]]:
                flag[k] = True
    return flag.astype(float)


def build_panel(
    events: pd.DataFrame,
    extractions: pd.DataFrame,
    bars: pd.DataFrame,
    quotes: pd.DataFrame,
    cfg: RunConfig,
    daily_bars: pd.DataFrame | None = None,
    event_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """`bars` are minute bars (at least around events); `daily_bars`, if given, feed the
    20-day stats instead (one bar per session is enough), which keeps real-data pulls small.
    `event_features` (event_id + numeric columns) must be known before the news."""
    validate(extractions, EXTRACTIONS, "extractions")
    book = QuoteBook(quotes)
    quotes_by_sym = (
        {s: g.sort_values("ts") for s, g in quotes.groupby("symbol")}
        if "n_quotes" in quotes
        else {}
    )
    bench = cfg.data.benchmark
    stats = daily_stats(daily_bars if daily_bars is not None else bars).merge(
        daily_spreads(quotes), on=["symbol", "session_date"], how="left"
    )
    bars_by_sym = {s: g.sort_values("ts") for s, g in bars.groupby("symbol")}
    closes = session_closes(daily_bars if daily_bars is not None else bars)

    ev = events.merge(
        extractions.drop(columns=["method"]), on="article_id", how="left", validate="many_to_one"
    )
    for t in ("earnings", "analyst", "guidance"):
        ev[f"is_{t}"] = (ev["event_type"] == t).astype(float)
    # RAG extraction adds the LLM's own novelty call; other event-level features (stage 4b
    # signals, source features such as earnings surprises) join below via `event_features`.
    extra_cols = [c for c in OPTIONAL_TEXT_FIELDS if c in ev and ev[c].notna().any()]

    rows = []
    for d in cfg.align.delays_min:
        for h in cfg.align.horizons:
            x = ev.copy()
            x["delay_min"] = d
            x["horizon"] = h
            close_t0 = pd.to_datetime([session_close(s) for s in x["session_date"]], utc=True)
            start = x["tau"]
            if cfg.align.entry_anchor == "open":  # wait for the regular open of t0
                open_t0 = pd.to_datetime([session_open(s) for s in x["session_date"]], utc=True)
                start = start.where(start >= open_t0, pd.Series(open_t0, index=x.index))
            x["entry_ts"] = start + pd.Timedelta(minutes=d)
            x["exit_ts"] = [horizon_exit(s, h) for s in x["session_date"]]
            x = x[(x["entry_ts"] < close_t0) & (x["exit_ts"] > x["entry_ts"])]
            rows.append(x)
    panel = pd.concat(rows, ignore_index=True)

    out = []
    for sym, g in panel.groupby("symbol"):
        g = g.copy()
        hedge = cfg.data.sector_etf.get(sym, bench)
        p0 = g["tau"] - pd.Timedelta(minutes=1)
        pre = p0 - pd.Timedelta(minutes=cfg.align.pre_window_min)
        q_entry = book.at(sym, g["entry_ts"])
        q_exit = book.at(sym, g["exit_ts"])
        m0, m_pre = book.mid(sym, p0), book.mid(sym, pre)
        b0, b_pre = book.mid(hedge, p0), book.mid(hedge, pre)
        b_entry, b_exit = book.mid(hedge, g["entry_ts"]), book.mid(hedge, g["exit_ts"])
        me, mx = q_entry["mid"].to_numpy(), q_exit["mid"].to_numpy()

        g["ar_react"] = np.log(me / m0) - np.log(b_entry / b0)
        g["pre_runup"] = np.log(m0 / m_pre) - np.log(b0 / b_pre)
        g["spread_bps_entry"] = (q_entry["ask"] - q_entry["bid"]).to_numpy() / me * 1e4
        g["quote_imb"] = (
            (q_entry["bid_size"] - q_entry["ask_size"])
            / (q_entry["bid_size"] + q_entry["ask_size"])
        ).to_numpy()
        g["price"] = m0
        age = g["entry_ts"].reset_index(drop=True) - q_entry["quote_ts"]
        g["quote_age_min"] = (age.dt.total_seconds() / 60).to_numpy()
        g["entry_bid"], g["entry_ask"] = q_entry["bid"].to_numpy(), q_entry["ask"].to_numpy()
        g["exit_bid"], g["exit_ask"] = q_exit["bid"].to_numpy(), q_exit["ask"].to_numpy()
        g["ssr"] = rule201_flag(g["entry_ts"], closes.get(sym), bars_by_sym.get(sym))
        g["bench_ret"] = np.log(b_exit / b_entry)
        g["target"] = np.log(mx / me) - g["bench_ret"]
        if sym in bars_by_sym:
            bs = bars_by_sym[sym]
            g["vol_since_tau"] = _volume_since(bs, g["tau"], g["entry_ts"])
            if "dollar_vol" in bs:
                g["dvol_since_tau"] = _volume_since(bs, g["tau"], g["entry_ts"], "dollar_vol")
        else:
            g["vol_since_tau"] = np.nan
        if sym in quotes_by_sym:  # quote updates in the minutes fully between tau and entry
            qs = quotes_by_sym[sym].assign(ts=lambda x: x["ts"] - pd.Timedelta(minutes=1))
            g["nq_since_tau"] = _volume_since(qs, g["tau"], g["entry_ts"], "n_quotes")
        out.append(g)
    panel = pd.concat(out, ignore_index=True)

    panel = panel.merge(stats, on=["symbol", "session_date"], how="left")
    # minutes since the news (= delay_min unless the entry waited for the open)
    elapsed = (panel["entry_ts"] - panel["tau"]).dt.total_seconds() / 60
    panel["vol_surge"] = panel["vol_since_tau"] / (panel["minute_volume"] * elapsed)
    panel["horizon_days"] = panel["horizon"].map(HORIZON_DAYS).astype(float)
    panel["overnight"] = panel["overnight"].astype(float)
    tau_et = panel["tau"].dt.tz_convert("America/New_York")
    panel["after_close"] = ((panel["overnight"] > 0) & (tau_et.dt.hour >= 12)).astype(float)
    panel["log_delay"] = np.log(panel["delay_min"].astype(float))
    panel["vol_20d"] = panel["sigma_daily"]  # feature copy; sigma_daily itself is trading metadata
    panel = panel[(panel["price"] >= cfg.data.min_price) & panel["target"].notna()]
    if "text_available_at" in panel:
        # Point-in-time text: a row entered before the text could be read sees no text at all.
        unread = (panel["entry_ts"] < panel["text_available_at"]).to_numpy()
        panel.loc[unread, TEXT_FEATURES + extra_cols] = np.nan
        panel["text_ready"] = (~unread).astype(float)
        extra_cols = [*extra_cols, "text_ready"]
    a = cfg.align
    if a.max_entry_spread_bps is not None:
        panel = panel[panel["spread_bps_entry"] <= a.max_entry_spread_bps]
    if a.max_quote_age_min is not None:
        panel = panel[panel["quote_age_min"] <= a.max_quote_age_min]

    keep = (
        PANEL_ID_COLS
        + PANEL_LABEL_COLS
        + ["event_type", "adv_usd", "sigma_daily", "price", "avg_exit_spread_bps", "ssr"]
        + TEXT_FEATURES
        + ["ar_react", "pre_runup", "spread_bps_entry", "quote_imb", "vol_surge", "mom_5d"]
        + ["overnight", "horizon_days", "after_close", "log_delay", "vol_20d", "quote_age_min"]
        + [c for c in ("dvol_since_tau", "nq_since_tau") if c in panel]
        + extra_cols
    )
    panel = panel[keep]
    if event_features is not None and len(event_features):
        extra = event_features.drop(
            columns=[c for c in event_features if c in keep and c != "event_id"]
        )
        panel = panel.merge(extra, on="event_id", how="left", validate="many_to_one")
        if "text_ready" in panel:
            # the same clock for text features that arrive at event level (dictionary, LLM probes)
            text_cols = [c for c in extra if c.startswith(TEXT_EVENT_PREFIXES) or c == "log_words"]
            late = panel["text_ready"] == 0
            panel.loc[late, text_cols] = np.nan
            if "has_text" in panel:
                panel.loc[late, "has_text"] = 0.0
    return panel.reset_index(drop=True)

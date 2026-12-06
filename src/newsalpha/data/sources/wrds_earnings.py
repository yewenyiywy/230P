"""Earnings releases of S&P 500 firms with TAQ quotes: the real-data source for the
post-release study.

Reads what `newsalpha prep-events` and `newsalpha pull-taq` wrote under <data.root>:
    interim/earnings_events.parquet     one row per IBES announcement (prep/earnings.py)
    raw/taq/nbbo, raw/taq/trades        minute NBBO and consolidated trade bars (prep/taq.py)
    raw/daily_returns.parquet           CRSP daily (Compustat after 2025), for 20-day stats

    interim/press_releases.parquet      optional: 8-K Exhibit 99.1 text (prep/press_release_part1.py)

Without the press-release file ARTICLES carry a headline only (the no-text rungs of the
benchmark ladder read numbers, not words). With it, the text is in `body` and
`text_available_at` says from when it may be read (`data.text_clock`).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from newsalpha.config import DataConfig, RunConfig
from newsalpha.data.prep.earnings import calibrate_release
from newsalpha.data.prep.taq import load_bars, load_quotes, trade_counts

log = logging.getLogger(__name__)

# Known before the news hits; never anything measured after it (e.g. the calibration shift).
EVENT_FEATURES = [
    "sue_std", "sue_price", "sue_srw", "disp", "log_numest",
    "log_mcap", "bm", "ret_21d", "mom_12_1",
]  # fmt: skip
# Fixed clipping (no sample statistics, so no look-ahead in the scaling itself).
CLIP = {"sue_std": 20.0, "sue_price": 0.05, "sue_srw": 0.1, "disp": 0.05}


class WrdsEarningsSource:
    def __init__(self, cfg: DataConfig):
        self.cfg = cfg
        self.root = Path(cfg.root)
        ev = pd.read_parquet(self.root / "interim" / "earnings_events.parquet")
        ev = ev[ev["session"] != "non_trading_day"]
        ev = ev[(ev["anndats"] >= cfg.events_start) & (ev["anndats"] <= cfg.events_end)]
        if cfg.symbols:
            ev = ev[ev["symbol"].isin(cfg.symbols)]
        self._quotes: pd.DataFrame | None = None
        self._bars: pd.DataFrame | None = None
        self.events = self._calibrated(ev.reset_index(drop=True))

    # -------------------------------------------------------------- market data
    @property
    def quotes_all(self) -> pd.DataFrame:
        if self._quotes is None:
            self._quotes = load_quotes(self.root / "raw" / "taq")
        return self._quotes

    @property
    def bars_all(self) -> pd.DataFrame:
        if self._bars is None:
            self._bars = load_bars(self.root / "raw" / "taq")
        return self._bars

    def _calibrated(self, ev: pd.DataFrame) -> pd.DataFrame:
        out = calibrate_release(ev, trade_counts(self.bars_all))
        found = out["calib_shift_min"].notna()
        moved = found & (out["calib_shift_min"] != 0)
        log.info(
            "release calibration: burst found for %d of %d events, %d moved, median |shift| %.1f min",
            found.sum(), len(out), moved.sum(), out.loc[moved, "calib_shift_min"].abs().median(),
        )  # fmt: skip
        return out

    # -------------------------------------------------------------- contracts
    def press_releases(self) -> pd.DataFrame | None:
        p = self.root / "interim" / "press_releases.parquet"  # `newsalpha prep-text`
        if not p.exists():
            return None
        pr = pd.read_parquet(p)
        return pr[pr["text"].str.len() > 0][["event_id", "accepted_utc", "text"]]

    def articles(self) -> pd.DataFrame:
        e = self.events
        created = pd.to_datetime(e["release_utc"], utc=True)
        out = self._articles_frame(e, created)
        pr = self.press_releases()
        if pr is None:
            return out
        m = out.merge(pr, left_on="article_id", right_on="event_id", how="left")
        out["body"] = m["text"].fillna("").to_numpy()
        filed = pd.to_datetime(m["accepted_utc"], utc=True)
        # never readable before the release itself; with the filing clock, not before EDGAR has it
        ready = (
            created if self.cfg.text_clock == "release" else filed.where(filed > created, created)
        )
        out["text_available_at"] = ready.where(m["text"].notna().to_numpy(), created).to_numpy()
        out["text_available_at"] = pd.to_datetime(out["text_available_at"], utc=True)
        return out

    @staticmethod
    def _articles_frame(e: pd.DataFrame, created: pd.Series) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "article_id": e["event_id"].astype(str),
                "symbol": e["symbol"].astype(str),
                "created_at": created,
                "updated_at": created,
                "headline": e["symbol"]
                + " reports quarter ended "
                + e["pends"].dt.strftime("%Y-%m-%d"),
                "summary": "",
                "body": "",
                "source": "ibes+8k",
            }
        )

    def minute_bars(
        self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        b = self.bars_all
        return b[b["symbol"].isin(symbols) & (b["ts"] >= start) & (b["ts"] < end)]

    def quotes(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        q = self.quotes_all
        return q[q["symbol"].isin(symbols) & (q["ts"] >= start) & (q["ts"] <= end)]

    def bulk_market(self, events: pd.DataFrame, cfg: RunConfig):
        """(minute bars, minute quotes, daily bars) for every event and the benchmark."""
        syms = set(events["symbol"]) | {cfg.data.benchmark}
        bars = self.bars_all[self.bars_all["symbol"].isin(syms)]
        quotes = self.quotes_all[self.quotes_all["symbol"].isin(syms)]
        return bars, quotes, self.daily_bars()

    def daily_bars(self) -> pd.DataFrame:
        """CRSP daily as one bar per session, stamped at 16:00 ET, under every symbol a
        permno traded as (ticker changes keep the full history)."""
        dr = pd.read_parquet(self.root / "raw" / "daily_returns.parquet")
        alias = self.events[["permno", "symbol"]].drop_duplicates()
        d = dr.merge(alias, on="permno")
        px = d["prc"].astype(float).abs()
        ts = (pd.to_datetime(d["date"]) + pd.Timedelta(hours=16)).dt.tz_localize("America/New_York")
        out = pd.DataFrame(
            {
                "symbol": d["symbol"],
                "ts": ts.dt.tz_convert("UTC"),
                "close": px,
                "volume": d["vol"].astype(float),
                "ret": d["ret"].astype(float),
                "dollar_vol": px * d["vol"].astype(float),
            }
        )
        return out.dropna(subset=["close"])

    def event_features(self) -> pd.DataFrame:
        f = self.events[["event_id", *EVENT_FEATURES]].copy()
        # text features of the press release (known at tau), keyed by the raw event_id
        for name in self.cfg.event_feature_files:
            t = pd.read_parquet(self.root / "interim" / name)
            f = f.merge(t, on="event_id", how="left", validate="one_to_one")
        if self.cfg.event_feature_files:
            f["has_text"] = f.filter(regex="^(lm_|llm_)").notna().any(axis=1).astype(float)
        # align.build_events keys events as "<article_id>:<symbol>"
        f["event_id"] = (
            self.events["event_id"].astype(str) + ":" + self.events["symbol"].astype(str)
        )
        for c, lim in CLIP.items():
            f[c] = f[c].clip(-lim, lim)
        f["sue_pos"] = np.sign(self.events["surprise"]).astype(float)
        return f

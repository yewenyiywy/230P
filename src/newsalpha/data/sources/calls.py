"""Earnings calls: the tables the team keeps under <data.root> (synced from Drive).

    raw/calls.parquet                   one row per call: keydevid, transcriptid, permno,
                                        call_start_utc, audiolengthsec, time_missing
    raw/call_symbols.parquet            keydevid -> symbol, day0, day1, in_databento
    raw/ibes_surprise.parquet           keydevid -> sue_std, sue_price, sue_srw (optional)
    raw/intraday_1m/day0=YYYY-MM-DD.parquet   minute trade bars, day0 04:00 ET to day1 20:00 ET
    raw/daily_returns.parquet           permno, date, ret (optional; the previous-close clock)
    raw/transcripts/year=YYYY/part-*.parquet  one row per spoken component
    processed/finbert_call_tone.parquet       transcriptid -> tone of three parts of the call

Timing. A call is a stream: it starts at `call_start_utc` and its last word is spoken at
`call_end_utc` = start + recording length. Nothing computed from the whole transcript can be
known before the end, so every text feature of a call is dated `call_end_utc` plus whatever
processing allowance the caller adds (evaluation/clocks.py). The transcripts carry no
per-component time stamps and no "transcript published at" time; the recording length is
the only completion evidence there is.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SUE = ["sue_std", "sue_price", "sue_srw"]
TONE_PARTS = ["mgmt_prepared", "mgmt_answers", "analyst_questions"]
# transcriptcomponenttypeid: 1 operator opening, 2 prepared remarks, 3 question, 4 answer,
# 7 operator during Q&A
QUESTION, ANSWER = 3, 4


class CallsData:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def calls(self) -> pd.DataFrame:
        """One row per call with a usable clock: start, end, symbol, sessions, surprise."""
        c = pd.read_parquet(self.root / "raw" / "calls.parquet")
        s = pd.read_parquet(self.root / "raw" / "call_symbols.parquet")
        c = c[~c["time_missing"]].merge(
            s[["keydevid", "symbol", "day0", "day1", "in_databento"]], on="keydevid"
        )
        ibes = self.root / "raw" / "ibes_surprise.parquet"
        if ibes.exists():
            c = c.merge(pd.read_parquet(ibes)[["keydevid", *SUE]], on="keydevid", how="left")
        c["call_start_utc"] = pd.to_datetime(c["call_start_utc"], utc=True)
        c["call_end_utc"] = c["call_start_utc"] + pd.to_timedelta(c["audiolengthsec"], unit="s")
        c["day0"] = pd.to_datetime(c["day0"]).dt.normalize()
        c["day1"] = pd.to_datetime(c["day1"]).dt.normalize()
        et = c["call_start_utc"].dt.tz_convert("America/New_York")
        minute = et.dt.hour * 60 + et.dt.minute
        c["timing"] = "intraday"
        c.loc[minute < 9 * 60 + 30, "timing"] = "before_open"
        c.loc[minute >= 16 * 60, "timing"] = "after_close"
        return c.reset_index(drop=True)

    def tone(self) -> pd.DataFrame:
        """FinBERT tone per call: tone_<part> for prepared remarks, answers, questions."""
        t = pd.read_parquet(self.root / "processed" / "finbert_call_tone.parquet")
        out = t[["transcriptid"]].copy()
        for part in TONE_PARTS:
            out[f"tone_{part}"] = t[f"{part}_tone"].astype(float)
        # answers more negative than the script: management loses its composure off-script
        out["tone_answers_minus_prepared"] = out["tone_mgmt_answers"] - out["tone_mgmt_prepared"]
        return out

    def bars(self, day0s) -> pd.DataFrame:
        """Minute bars of every call whose day0 is in `day0s` (missing days are skipped)."""
        frames = []
        for d in sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in day0s}):
            p = self.root / "raw" / "intraday_1m" / f"day0={d}.parquet"
            if p.exists():
                b = pd.read_parquet(p).rename(columns={"ts_event": "ts"})
                b["day0"] = pd.Timestamp(d)
                frames.append(b[["day0", "symbol", "ts", "close", "volume"]])
        if not frames:
            return pd.DataFrame(columns=["day0", "symbol", "ts", "close", "volume"])
        out = pd.concat(frames, ignore_index=True)
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
        return out

    def daily(self) -> pd.DataFrame | None:
        p = self.root / "raw" / "daily_returns.parquet"
        if not p.exists():
            return None
        d = pd.read_parquet(p)
        missing = {"permno", "date", "ret"} - set(d.columns)
        if missing:
            raise ValueError(f"{p} lacks columns {sorted(missing)}; has {list(d.columns)}")
        d = d[["permno", "date", "ret"]].copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        return d

    def components(self, year: int) -> pd.DataFrame:
        files = sorted((self.root / "raw" / "transcripts" / f"year={year}").glob("part-*.parquet"))
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def call_text(components: pd.DataFrame, max_chars: int | None = None) -> pd.DataFrame:
    """One text per call, in speaking order, for a reader that takes the whole call.

    Operator lines are dropped. Each analyst question stays directly above the answers it
    drew, labelled Q: / A:, because an answer such as "yes, that is right" means nothing
    without its question. Returns transcriptid, prepared, qa, n_pairs.
    """
    c = components[components["speakertypename"] != "Operator"].sort_values(
        ["transcriptid", "componentorder"]
    )
    c = c[c["componenttext"].fillna("").str.strip() != ""]
    rows = []
    for tid, g in c.groupby("transcriptid", sort=False):
        prepared = "\n\n".join(g.loc[g["section"] == "presentation", "componenttext"])
        qa = g[g["section"] == "qa"]
        label = qa["transcriptcomponenttypeid"].map({QUESTION: "Q: ", ANSWER: "A: "}).fillna("")
        qa_text = "\n\n".join(label + qa["componenttext"])
        if max_chars is not None:
            prepared, qa_text = prepared[:max_chars], qa_text[:max_chars]
        rows.append(
            {
                "transcriptid": tid,
                "prepared": prepared,
                "qa": qa_text,
                "n_pairs": int((qa["transcriptcomponenttypeid"] == QUESTION).sum()),
            }
        )
    return pd.DataFrame(rows, columns=["transcriptid", "prepared", "qa", "n_pairs"])

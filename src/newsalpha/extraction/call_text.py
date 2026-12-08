"""Earnings-call text by speaker group, and the dictionary reader of it.

Input: the cleaned turns the team keeps under interim/turns_clean/year=YYYY.parquet, one row
per spoken turn (transcriptid, section, speakertypename, text_clean, n_sent_kept). The three
groups are the ones the FinBERT tone was computed on, so a second reader of the calls
(the dictionary here, an LLM through `read-llm --calls`) scores the same text:

    prep   prepared remarks       presentation section, executives
    ans    management answers     Q&A section, executives
    q      analyst questions      Q&A section, analysts

Nothing here knows about time. A score of a call is dated by the caller: no earlier than the
end of the call, and no earlier than the transcript it was computed from (evaluation/clocks.py).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd

GROUPS = {"prep": "prepared remarks", "ans": "management answers", "q": "analyst questions"}
_WORD = re.compile(r"[a-z]+")


def turns(turns_dir: str | Path, years: list[int] | None = None) -> pd.DataFrame:
    """Cleaned turns with a `group` column; operator turns and empty turns are dropped."""
    files = sorted(Path(turns_dir).glob("year=*.parquet"))
    if years is not None:
        files = [f for f in files if int(f.stem.split("=")[1]) in set(years)]
    if not files:
        raise FileNotFoundError(f"no year=*.parquet under {turns_dir}")
    t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    t = t[t["text_clean"].notna() & (t["n_sent_kept"] > 0)]
    exe, qa = t["speakertypename"] == "Executives", t["section"] == "qa"
    t["group"] = None
    t.loc[exe & (t["section"] == "presentation"), "group"] = "prep"
    t.loc[exe & qa, "group"] = "ans"
    t.loc[(t["speakertypename"] == "Analysts") & qa, "group"] = "q"
    return t[t["group"].notna()].reset_index(drop=True)


class LMCounter:
    """Loughran-McDonald word counts with pysentiment2's lists, tokenizer and stop words.

    The same reader as `earnings_text.dictionary_features` (the B2 rung), with the stem of
    each distinct word looked up once: a call has thousands of words, the vocabulary is small."""

    def __init__(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pysentiment2 as ps

            lm = ps.LM()
        tok = lm._tokenizer
        self._stem, self._stop, self._pos, self._neg = (
            tok._stemmer.stem,
            tok._stopset,
            lm._posset,
            lm._negset,
        )
        self._code: dict[str, int] = {}

    def counts(self, text: str) -> tuple[int, int, int]:
        """(positive words, negative words, words) after stop words are removed."""
        p = n = k = 0
        for w in _WORD.findall(text.lower()):
            c = self._code.get(w)
            if c is None:
                s = self._stem(w)
                c = 2 if s in self._stop else 1 if s in self._pos else -1 if s in self._neg else 0
                self._code[w] = c
            if c == 2:
                continue
            k += 1
            p += c == 1
            n += c == -1
        return p, n, k


def dictionary_counts(turns_dir: str | Path, years: list[int] | None = None) -> pd.DataFrame:
    """One row per call and group: pos, neg, tok (word counts) and sent (sentences read)."""
    t, lm = turns(turns_dir, years), LMCounter()
    c = pd.DataFrame(
        [lm.counts(x) for x in t["text_clean"]], index=t.index, columns=["pos", "neg", "tok"]
    )
    c["transcriptid"], c["group"], c["sent"] = t["transcriptid"], t["group"], t["n_sent_kept"]
    return c.groupby(["transcriptid", "group"], as_index=False)[["pos", "neg", "tok", "sent"]].sum()


def dictionary_tone(counts: pd.DataFrame) -> pd.DataFrame:
    """Wide table, one row per call: lm_<group> = (pos - neg) / (pos + neg), the tone of the
    B2 rung, and lmw_<group> = (pos - neg) / words. A group without a scored word is missing."""
    w = counts.pivot(index="transcriptid", columns="group", values=["pos", "neg", "tok"])
    out = pd.DataFrame(index=w.index)
    for g in GROUPS:
        if ("pos", g) not in w:
            continue
        net, hits = w[("pos", g)] - w[("neg", g)], w[("pos", g)] + w[("neg", g)]
        out[f"lm_{g}"] = (net / hits.where(hits > 0)).astype(float)
        out[f"lmw_{g}"] = (net / w[("tok", g)].where(w[("tok", g)] > 0)).astype(float)
    return out.reset_index()


def prepared_text(turns_dir: str | Path, years: list[int] | None = None) -> pd.DataFrame:
    """event_id (the transcript id, as text) and the prepared remarks in speaking order: the
    table `earnings_text.run_llm` reads instead of the press releases."""
    t = turns(turns_dir, years)
    t = t[t["group"] == "prep"].sort_values(["transcriptid", "componentorder"])
    out = t.groupby("transcriptid")["text_clean"].agg("\n".join).rename("text").reset_index()
    out["event_id"] = out.pop("transcriptid").astype(str)
    return out[["event_id", "text"]]

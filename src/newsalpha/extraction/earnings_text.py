"""Text features of earnings press releases: the text rungs of the benchmark ladder.

    B2  dictionary   Loughran-McDonald tone + guidance phrases (counted in code)
    B3  llm          an LLM reads the release and fills `EarningsRead`

Both read `interim/press_releases.parquet` (`data.prep.press_release_part1`) and write one
parquet of event-level features (raw event_id + columns), which the wrds_earnings
source merges through `data.event_feature_files`. The text is the press release
published at the release, so these features are known at tau.

The LLM runs behind any OpenAI-compatible chat endpoint (mlx_lm.server on a Mac,
vLLM on the GPU server). Its knowledge must end before `eval.test_start`: the model
is pinned by name and revision in the config and recorded in every cached answer.
Answers are cached per (model, prompt, text hash) in a JSONL file, so a run can be
stopped and resumed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests
from pydantic import BaseModel, Field, ValidationError, field_validator

log = logging.getLogger(__name__)
PROMPTS = Path(__file__).parent / "prompts"

# ---------------------------------------------------------------- text preparation
_STOP = re.compile(
    r"^(forward[- ]looking statements?|cautionary (note|statement)|safe harbor|"
    r"use of non-gaap|non-gaap financial measures|about [A-Z])",
    re.I,
)
_OUTLOOK = re.compile(
    r"\b(outlook|guidance|expects?|anticipates?|forecast|full[- ]year|fiscal 20\d\d)\b", re.I
)


def prose(text: str, max_chars: int = 5000, outlook_chars: int = 1500) -> str:
    """The narrative part of a release: no tables, no boilerplate.

    Keeps lines with words (not number grids), stops at the forward-looking-statements /
    non-GAAP / "About the company" boilerplate, then appends outlook sentences found
    beyond the first `max_chars`."""
    keep: list[str] = []
    for ln in text.split("\n"):
        s = ln.strip()
        if len(s) < 25 or re.match(r"(?i)^exhibit 99", s):
            continue
        if _STOP.match(s) and keep:
            break
        if sum(c.isdigit() for c in s) / len(s) > 0.25:
            continue
        keep.append(s)
    body = "\n".join(keep)
    head = body[:max_chars]
    tail = [s for s in keep if _OUTLOOK.search(s) and s not in head]
    extra = "\n".join(tail)[:outlook_chars]
    return head + ("\n[...]\n" + extra if extra else "")


# ---------------------------------------------------------------- B2: dictionary
_GUIDE = r"(guidance|outlook|forecast|full[- ]year|expectations?|targets?)"
_UP = r"(rais\w*|increas\w*|lift\w*|improv\w*|boost\w*|upgrad\w*)"
_DOWN = r"(lower\w*|reduc\w*|cut|cuts|decreas\w*|narrow\w* .{0,20}low\w*|downgrad\w*)"
_SAME = r"(reaffirm\w*|reiterat\w*|maintain\w*|confirm\w*)"


def _near(a: str, b: str) -> re.Pattern:
    return re.compile(rf"\b{a}\b[^.\n]{{0,60}}\b{b}\b|\b{b}\b[^.\n]{{0,40}}\b{a}\b", re.I)


_G_UP, _G_DOWN, _G_SAME = _near(_UP, _GUIDE), _near(_DOWN, _GUIDE), _near(_SAME, _GUIDE)


def dictionary_features(texts: pd.Series) -> pd.DataFrame:
    """Loughran-McDonald tone (pysentiment2's LM lists) and guidance phrases."""
    import pysentiment2 as ps

    lm = ps.LM()
    rows = []
    for t in texts.fillna(""):
        p = prose(t, max_chars=20000, outlook_chars=0)
        toks = lm.tokenize(p)
        n = max(len(toks), 1)
        sc = lm.get_score(toks)
        rows.append(
            {
                "lm_pos": sc["Positive"] / n,
                "lm_neg": sc["Negative"] / n,
                "lm_tone": (sc["Positive"] - sc["Negative"])
                / max(sc["Positive"] + sc["Negative"], 1),
                "log_words": np.log1p(len(toks)),
                "g_raise": float(len(_G_UP.findall(p)) > 0),
                "g_lower": float(len(_G_DOWN.findall(p)) > 0),
                "g_reaffirm": float(len(_G_SAME.findall(p)) > 0),
                "w_record": float(len(re.findall(r"\brecord\b", p, re.I))),
            }
        )
    return pd.DataFrame(rows, index=texts.index)


def build_dictionary_features(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    pr = pd.read_parquet(root / "interim" / "press_releases.parquet")
    out = pd.concat([pr[["event_id"]], dictionary_features(pr["text"])], axis=1)
    out.to_parquet(root / "interim" / "text_dictionary.parquet", index=False)
    log.info("dictionary features: %d events", len(out))
    return out


# ---------------------------------------------------------------- B3: LLM
MIN_PROSE = 400  # characters of narrative text below which the LLM is not asked
GUIDANCE = {
    "raised": 1.0,
    "initiated": 0.0,
    "maintained": 0.0,
    "not_given": 0.0,
    "lowered": -1.0,
    "withdrawn": -1.0,
}


GUIDANCE_SYNONYMS = {
    "increased": "raised", "raise": "raised", "upgraded": "raised",
    "reduced": "lowered", "cut": "lowered", "lower": "lowered", "decreased": "lowered",
    "reaffirmed": "maintained", "reiterated": "maintained", "confirmed": "maintained",
    "unchanged": "maintained", "provided": "initiated", "issued": "initiated",
    "suspended": "withdrawn", "pulled": "withdrawn", "none": "not_given", "not_provided": "not_given",
}  # fmt: skip


def _clip_int(lo: int, hi: int):
    def f(v):
        try:
            return int(max(lo, min(hi, round(float(v)))))
        except (TypeError, ValueError):
            return 0

    return f


class EarningsRead(BaseModel):
    results: int = 0
    guidance: Literal["raised", "lowered", "maintained", "initiated", "withdrawn", "not_given"] = (
        "not_given"
    )
    guidance_signal: int = 0
    margin_trend: int = 0
    demand_outlook: int = 0
    one_time_items: int = 0
    capital_return: int = 0
    tone: int = 0
    surprise_language: int = 0
    expected_reaction: int = 0
    confidence: float = Field(default=0.0, ge=0, le=1)
    reason: str = ""

    @field_validator(
        "results", "guidance_signal", "demand_outlook", "tone", "expected_reaction", mode="before"
    )
    @classmethod
    def _c2(cls, v):
        return _clip_int(-2, 2)(v)

    @field_validator(
        "margin_trend", "one_time_items", "capital_return", "surprise_language", mode="before"
    )
    @classmethod
    def _c1(cls, v):
        return _clip_int(-1, 1)(v)

    @field_validator("guidance", mode="before")
    @classmethod
    def _g(cls, v):
        v = str(v or "").strip().lower().replace(" ", "_")
        return (
            GUIDANCE_SYNONYMS.get(v, v) if GUIDANCE_SYNONYMS.get(v, v) in GUIDANCE else "not_given"
        )

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v):
        try:
            return float(min(1.0, max(0.0, float(v))))
        except (TypeError, ValueError):
            return 0.0


def _strip_comments(s: str) -> str:
    """Drop // comments outside strings (models copy them from the prompt's schema)."""
    out, in_str, esc, i = [], False, False, 0
    while i < len(s):
        c = s[i]
        if in_str:
            out.append(c)
            esc = (c == "\\") and not esc
            if c == '"' and not esc:
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif s.startswith("//", i):
            while i < len(s) and s[i] != "\n":
                i += 1
            continue
        else:
            out.append(c)
        i += 1
    return "".join(out)


def parse_json(content: str) -> dict:
    """First {...} object in the reply (local models wrap it in prose or fences, and copy
    the schema's // comments); trailing commas are tolerated."""
    a, b = content.find("{"), content.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in reply")
    body = re.sub(r",\s*([}\]])", r"\1", _strip_comments(content[a : b + 1]))
    return json.loads(body)


SYSTEM = "You are an equity analyst. You read one company's quarterly earnings press release, as it is published."

# Yes/No questions scored by the probability of "Yes" (from the first token's logprobs):
# a continuous reading, where a small model's discrete ratings barely vary.
PROBES = {
    "good": "Is this earnings release good news for the company's stock price over the next day?",
    "beat": "Do the reported results look better than investors were likely expecting?",
    "raise": "Did the company raise its forward guidance compared with its previous guidance?",
    "lower": "Did the company lower its forward guidance compared with its previous guidance?",
    "margin": "Did the company's margins improve compared with a year ago?",
    "negative": "Does the release disclose a material negative surprise, such as large charges, "
    "impairments, an investigation, or weakening demand?",
}  # fmt: skip


# The same six questions about the prepared remarks of the call (read-llm --calls). Only the
# probes are asked of a call: the JSON fields describe a press release.
CALL_SYSTEM = "You are an equity analyst. You read the prepared remarks that management gave on one company's quarterly earnings call."
CALL_PROBES = {
    "good": "Are these remarks good news for the company's stock price over the next day?",
    "beat": "Do the results described look better than investors were likely expecting?",
    "raise": "Did the company raise its forward guidance compared with its previous guidance?",
    "lower": "Did the company lower its forward guidance compared with its previous guidance?",
    "margin": "Did the company's margins improve compared with a year ago?",
    "negative": "Do the remarks disclose a material negative surprise, such as large charges, "
    "impairments, an investigation, or weakening demand?",
}  # fmt: skip


class EarningsLLM:
    """The press release goes first and the task after it, so every request about one
    release shares its prefix and the server's prompt cache reads the release once.

    source="call" reads the prepared remarks of an earnings call instead: its own system
    line and questions, probes only, and "_calls" in the version so nothing is mixed."""

    def __init__(self, base_url: str, model: str, prompt_version: str = "earnings_pr_v3",
                 temperature: float = 0.0, max_tokens: int = 200, timeout: int = 300,
                 fields: bool = True, source: str = "release", max_chars: int = 5000):  # fmt: skip
        if source not in ("release", "call"):
            raise ValueError(f"source must be 'release' or 'call', not {source!r}")
        self.base_url, self.model = base_url.rstrip("/"), model
        self.source, self.max_chars = source, max_chars
        fields = fields and source == "release"
        self.fields = fields  # also generate the EarningsRead JSON (slow: ~60% of the time)
        self.prompt_version = prompt_version
        self.task = (PROMPTS / f"{prompt_version}.md").read_text()
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.session = requests.Session()

    @property
    def version(self) -> str:
        tag = self.prompt_version if self.fields else "probes_v1"
        return f"{self.model.split('/')[-1]}_{tag}" + ("_calls" if self.source == "call" else "")

    def _chat(self, release: str, task: str, max_tokens: int, logprobs: bool = False) -> dict:
        payload: dict = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": CALL_SYSTEM if self.source == "call" else SYSTEM},
                {
                    "role": "user",
                    "content": f"{'EARNINGS CALL, PREPARED REMARKS' if self.source == 'call' else 'PRESS RELEASE'}:\n{release}\n\nTASK:\n{task}",
                },
            ],
        }
        if logprobs:
            payload.update({"logprobs": True, "top_logprobs": 10})
        r = self.session.post(
            f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()["choices"][0]

    def p_yes(self, release: str, question: str) -> float:
        ch = self._chat(release, question + " Answer Yes or No.", 1, logprobs=True)
        top = (ch.get("logprobs") or {}).get("content") or [{}]
        py = pn = 0.0
        for t in top[0].get("top_logprobs", []):
            w = str(t.get("token", "")).strip().lower()
            if w == "yes":
                py += float(np.exp(t["logprob"]))
            elif w == "no":
                pn += float(np.exp(t["logprob"]))
        return py / (py + pn) if py + pn > 0 else 0.5

    def read(self, text: str) -> tuple[EarningsRead, str, float, dict[str, float]]:
        """(parsed answer, raw reply, seconds, P(Yes) per probe). Unparseable -> zeros."""
        release = prose(text, max_chars=self.max_chars)
        t0 = time.time()
        probes = CALL_PROBES if self.source == "call" else PROBES
        probs = {k: self.p_yes(release, q) for k, q in probes.items()}
        if not self.fields:
            return EarningsRead(), "", time.time() - t0, probs
        content = self._chat(release, self.task, self.max_tokens)["message"]["content"]
        secs = time.time() - t0
        try:
            return EarningsRead.model_validate(parse_json(content)), content, secs, probs
        except (ValueError, ValidationError) as e:
            log.warning("unparseable LLM reply (%s): %r", e, content[:200])
            return EarningsRead(), content, secs, probs


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def run_llm(root: str | Path, llm: EarningsLLM, limit: int | None = None,
            event_ids: list[str] | None = None, seed: int = 0,
            texts: pd.DataFrame | None = None) -> pd.DataFrame:  # fmt: skip
    """Read every press release (resumable), then write interim/text_llm_<version>.parquet.

    Releases are read in a random (seeded) order, so a partial run already covers every
    year evenly and a preliminary ladder can be run before the reader has finished.
    `texts` (event_id, text) replaces the press releases, e.g. call_text.prepared_text."""
    root = Path(root)
    pr = (
        texts if texts is not None else pd.read_parquet(root / "interim" / "press_releases.parquet")
    )
    if event_ids is not None:
        pr = pr[pr["event_id"].isin(event_ids)]
    cache = root / "interim" / "llm_cache" / f"{llm.version}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            rec = json.loads(line)
            done[rec["event_id"] + rec["text_hash"]] = rec
    pr = pr.sample(frac=1.0, random_state=seed)
    todo = [r for r in pr.itertuples() if r.event_id + _hash(r.text) not in done]
    if limit is not None:
        todo = todo[:limit]
    log.info("LLM %s: %d cached, %d to read", llm.version, len(done), len(todo))
    secs: list[float] = []
    with cache.open("a") as fh:
        for i, r in enumerate(todo):
            if len(prose(r.text)) < MIN_PROSE:  # slides, exhibits lists: nothing to read
                probs: dict[str, float] = {}
                ans, raw, s, skipped = EarningsRead(), "", 0.0, True
            else:
                skipped = False
                for attempt in range(6):  # a local server may restart; wait for it
                    try:
                        ans, raw, s, probs = llm.read(r.text)
                        break
                    except requests.RequestException as e:
                        log.warning("LLM request failed for %s (%s); retrying", r.event_id, e)
                        time.sleep(20 * (attempt + 1))
                else:
                    continue
            rec = {"event_id": r.event_id, "text_hash": _hash(r.text), "model": llm.model,
                   "prompt": llm.prompt_version, "seconds": round(s, 2), "skipped": skipped,
                   "raw": raw, **ans.model_dump(), **{f"p_{k}": v for k, v in probs.items()}}  # fmt: skip
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[rec["event_id"] + rec["text_hash"]] = rec
            secs.append(s)
            if i % 50 == 0:
                left = (len(todo) - i - 1) * float(np.mean(secs)) / 3600
                log.info(
                    "LLM %d/%d, %.1f s each, ~%.1f h left", i + 1, len(todo), np.mean(secs), left
                )
    return llm_features(root, llm.version)


FIELD_COLS = ("results", "guidance_signal", "margin_trend", "demand_outlook", "one_time_items",
              "capital_return", "tone", "surprise_language", "expected_reaction", "confidence")  # fmt: skip


def llm_features(root: str | Path, version: str) -> pd.DataFrame:
    """Cached answers -> numeric features (one row per event, latest answer wins)."""
    root = Path(root)
    recs = [
        json.loads(x)
        for x in (root / "interim" / "llm_cache" / f"{version}.jsonl").read_text().splitlines()
    ]
    a = pd.DataFrame(recs).drop_duplicates("event_id", keep="last")
    a = a[~a.get("skipped", pd.Series(False, index=a.index)).fillna(False).astype(bool)]
    a = a.reset_index(drop=True)
    out = pd.DataFrame({"event_id": a["event_id"]})
    fields = bool(a.get("raw", pd.Series("", index=a.index)).astype(str).str.len().gt(0).any())
    if fields:
        for c in FIELD_COLS:
            out[f"llm_{c}"] = a[c].astype(float).to_numpy()
        out["llm_guidance"] = a["guidance"].map(GUIDANCE).astype(float).to_numpy()
        out["llm_guidance_given"] = (a["guidance"] != "not_given").astype(float).to_numpy()
        out["llm_score"] = out["llm_expected_reaction"] * out["llm_confidence"]
    for k in PROBES:
        if f"p_{k}" in a:
            out[f"llm_p_{k}"] = a[f"p_{k}"].astype(float).to_numpy()
    out.to_parquet(root / "interim" / f"text_llm_{version}.parquet", index=False)
    return out

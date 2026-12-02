"""Typed experiment configuration, loaded from YAML.

One YAML file fully describes a run. Its hash (see `config_hash`) keys every
cached artefact and every logged result, so two runs with the same config are
guaranteed to be comparable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Horizon = Literal["open_t0", "close_t0", "t1", "t3", "t5"]


def _default_horizons() -> list[Horizon]:
    return ["close_t0", "t1"]


class DataConfig(BaseModel):
    source: Literal["synthetic", "alpaca", "wrds_earnings"] = "synthetic"
    root: str = "data"  # local mirror of the Google Drive 230P folder
    symbols: list[str] = Field(default_factory=list)  # empty = all symbols the source returns
    start: str = "2016-01-01"
    end: str = "2026-11-01"
    benchmark: str = "SPY"
    sector_etf: dict[str, str] = Field(
        default_factory=dict
    )  # symbol -> hedge ETF; default benchmark
    min_price: float = 5.0
    # wrds_earnings only: sample of announcements built by `newsalpha prep-events`
    events_start: str = "2018-01-01"
    events_end: str = "2026-11-18"
    # read-only copies of EDGAR filing caches (e.g. the Part 1 notebook's data/raw/edgar)
    edgar_dirs: list[str] = Field(default_factory=list)
    # event-level feature tables under <root>/interim merged into the panel by event_id
    # (text features built by `newsalpha prep-text` / `newsalpha read-llm`)
    event_feature_files: list[str] = Field(default_factory=list)
    # synthetic-only knobs
    synthetic_symbols: int = 20
    synthetic_sessions: int = 60
    synthetic_seed: int = 7


class AlignConfig(BaseModel):
    delays_min: list[int] = Field(default_factory=lambda: [1, 5, 15, 30, 60])
    horizons: list[Horizon] = Field(default_factory=_default_horizons)
    pre_window_min: int = 30
    dedupe_hours: float = 24.0
    dedupe_similarity: float = 0.9
    max_revision_minutes: float = 60.0
    # Trade in pre-market (04:00-09:30 ET) and after-hours (close to close + 4 h) right after
    # the news, instead of waiting for the next open. Needs quotes in those sessions.
    extended_hours: bool = False
    # Tradability at entry (None = off): skip rows whose entry spread is wider than this,
    # or whose last quote is older than `max_quote_age_min` (no live market to trade in).
    max_entry_spread_bps: float | None = None
    max_quote_age_min: float | None = None


class ExtractionConfig(BaseModel):
    method: Literal["none", "rules", "dictionary", "llm"] = "rules"
    model: str = ""  # e.g. a vLLM-served model name
    base_url: str = "http://localhost:8000/v1"  # OpenAI-compatible endpoint
    prompt_version: str = "event_v1"
    temperature: float = 0.0
    model_cutoff: str | None = None  # LLM knowledge cutoff, ISO date; required for real runs


class TextLLMConfig(BaseModel):
    """The LLM that reads earnings press releases (`newsalpha read-llm`).

    No look-ahead: the weights must be frozen before `eval.test_start`. `released` is the
    date of the pinned weights (`revision`); read-llm refuses to run if it is not earlier."""

    base_url: str = "http://127.0.0.1:8089/v1"  # OpenAI-compatible (mlx_lm.server, vLLM)
    model: str = ""  # served model name (or local path)
    revision: str = ""  # pinned weights, e.g. a Hugging Face commit
    released: str | None = None  # ISO date the pinned weights were published
    prompt_version: str = "earnings_pr_v3"
    max_tokens: int = 200
    # also generate the discrete JSON reading (EarningsRead); False = Yes/No probes only
    fields: bool = False


class FeatureBlock(BaseModel):
    """One rung of the benchmark ladder: its features and the inputs of its reaction gap."""

    features: list[str]
    gap_features: list[str] = Field(default_factory=list)  # empty = no gap feature


class ModelConfig(BaseModel):
    kind: Literal["ridge", "lgbm"] = "lgbm"
    params: dict = Field(default_factory=dict)
    features: list[str] | None = None  # None = all feature columns
    # Inputs of the reaction-gap model; None = the text features (original behaviour), [] = off.
    gap_features: list[str] | None = None
    # Benchmark ladder for `newsalpha ablate`: name -> block, run in order on identical folds.
    blocks: dict[str, FeatureBlock] = Field(default_factory=dict)


Variant = Literal["long_short_hedged", "long_only_hedged", "short_only_hedged", "long_only"]


def is_hedged(variant: str) -> bool:
    return variant.endswith("_hedged")


class TradingConfig(BaseModel):
    variant: Variant = "long_short_hedged"
    kappa: float = 0.5  # trade only if edge > kappa * forecast sigma
    impact_k: float = 1.0
    borrow_bps_per_year: float = 100.0
    no_short_below_price: float = 10.0
    etf_half_spread_bps: float = 0.5
    cap_adv_frac: float = 0.01
    cap_capital_frac: float = 0.05
    risk_scale: float = 0.002  # notional = capital * risk_scale * edge / sigma_daily^2, then capped
    capital: float = 1_000_000.0
    # Extended-hours liquidity cap: notional <= this fraction of the dollar volume traded
    # between the news and entry (rows with `dvol_since_tau`; None = no extra cap).
    cap_ext_dvol_frac: float | None = None
    # SEC Rule 201: after a regular-hours drop of 10% from the prior close, a short sale may not
    # execute at or below the national best bid for the rest of that day and the next trading
    # day (extended hours included), so a backtest short that sells the bid is not possible.
    # True = skip shorts on panel rows flagged `ssr` (no-op without the column).
    rule201: bool = True


class EvalConfig(BaseModel):
    train_start: str = "2016-01-01"
    test_start: str = "2024-07-01"  # must be after the LLM's knowledge cutoff for headline results
    test_end: str | None = None
    retrain_every_months: int = 1
    min_train_events: int = 200
    min_tradable_delay_min: int = 5  # selection ignores delays faster than our measured latency
    n_trials_logged: int = 1  # updated from the experiment log; feeds the deflated Sharpe
    first_test: str | None = None  # first walk-forward test month (default: train_start)
    # Pre-registered strategy reported for every ladder block (besides validation selection).
    primary_delay_min: int | None = None
    primary_horizon: str | None = None
    # Trading variants searched on validation next to (delay, horizon); None = trading.variant.
    select_variants: list[Variant] | None = None


class RunConfig(BaseModel):
    name: str = "run"
    data: DataConfig = Field(default_factory=DataConfig)
    align: AlignConfig = Field(default_factory=AlignConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    text_llm: TextLLMConfig = Field(default_factory=TextLLMConfig)
    trading: TradingConfig = Field(default_factory=TradingConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)


def load_config(path: str | Path) -> RunConfig:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return RunConfig.model_validate(raw)


def config_hash(cfg: RunConfig) -> str:
    payload = json.dumps(cfg.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]

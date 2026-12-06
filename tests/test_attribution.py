"""A strategy's profit is split into the drift anyone could take and what the model chose."""

import numpy as np
import pandas as pd
import pytest

from newsalpha.config import TradingConfig
from newsalpha.evaluation.attribution import always, capacity_row, drift_by_delay, selection_value
from newsalpha.trading.backtest import backtest


def world(n=2000, drift=-0.004, skill=0.0, seed=0) -> pd.DataFrame:
    """Events whose stock falls by `drift` on average; `skill` ties the forecast to the move."""
    rng = np.random.default_rng(seed)
    entry = pd.Timestamp("2025-01-02 15:00", tz="UTC") + pd.to_timedelta(
        np.arange(n) % 250, unit="D"
    )
    move = drift + 0.02 * rng.normal(size=n)
    pred = skill * (move - drift) + 0.002 * rng.normal(size=n) - 0.003  # always negative-ish
    mid = 100.0
    return pd.DataFrame(
        {
            "delay_min": 2, "horizon": "close_t0", "pred": pred, "target": move,
            "entry_ts": entry, "exit_ts": entry + pd.Timedelta(hours=5),
            "session_date": entry.tz_localize(None).normalize(),
            "entry_bid": mid * 0.9998, "entry_ask": mid * 1.0002,
            "exit_bid": mid * np.exp(move) * 0.9998, "exit_ask": mid * np.exp(move) * 1.0002,
            "bench_ret": 0.0, "price": mid, "adv_usd": 5e8, "sigma_daily": 0.02, "sigma_hat": 0.02,
            "spread_bps_entry": 4.0, "avg_exit_spread_bps": 4.0, "overnight": 0.0, "ssr": 0.0,
            "event_type": "earnings", "horizon_days": 0.0,
        }
    )  # fmt: skip


CFG = TradingConfig(variant="short_only_hedged", kappa=0.0)


def test_always_short_recovers_the_drift_after_costs():
    w = world(drift=-0.004)
    r = always(w, CFG, -1)
    assert len(r) == len(w)
    assert 1e4 * r.mean() == pytest.approx(
        40 - 4 - 1, abs=12
    )  # 40 bp drift, ~4 bp spread, small costs
    assert always(w.assign(ssr=1.0), CFG, -1).empty  # no shorts while Rule 201 is on


def test_profit_from_drift_alone_shows_no_selection():
    w = world(drift=-0.004, skill=0.0)
    trades, _ = backtest(w, CFG, 2, "close_t0")
    a = selection_value(w, trades, CFG)[0]
    assert a["side"] == "short" and a["drift_bps"] > 20 and a["picked_bps"] > 20  # it makes money
    assert abs(a["selection_bps"]) < 15 and abs(a["selection_t"]) < 2  # but the model added nothing


def test_a_model_with_skill_shows_selection_without_any_drift():
    w = world(drift=0.0, skill=0.5)
    trades, _ = backtest(w, CFG, 2, "close_t0")
    a = selection_value(w, trades, CFG)[0]
    assert abs(a["drift_bps"]) < 12 and a["selection_bps"] > 30 and a["selection_t"] > 3
    assert a["n_picked"] < a["n_allowed"]


def test_drift_table_and_capacity_sizes():
    w = world(drift=-0.004)
    d = drift_by_delay(w, "close_t0")[0]
    assert d["delay_min"] == 2 and d["mean_bps"] == pytest.approx(-40, abs=12) and d["t"] < -3
    assert d["share_negative"] > 0.5 and "y2025" in d
    small, _ = backtest(w, CFG, 2, "close_t0")
    big, _ = backtest(w, CFG.model_copy(update={"capital": 1e9}), 2, "close_t0")
    assert capacity_row(big)["mean_notional"] > 10 * capacity_row(small)["mean_notional"]
    assert np.isnan(capacity_row(small.iloc[:0])["weighted_net_bps"])

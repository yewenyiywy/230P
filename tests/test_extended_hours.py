"""Extended-hours entry, tradability filters and release calibration (wrds_earnings study)."""

import numpy as np
import pandas as pd
import pytest

from newsalpha.align import build_events
from newsalpha.calendar import event_time, horizon_exit, session_open
from newsalpha.config import RunConfig, TradingConfig
from newsalpha.data.prep.earnings import calibrate_release
from newsalpha.evaluation.ablation import nw_tstat, ols_nw
from newsalpha.extraction.base import run_extractor
from newsalpha.extraction.rules import RulesExtractor
from newsalpha.features.gap import GapModel
from newsalpha.features.panel import build_panel
from newsalpha.schemas import feature_columns
from newsalpha.trading.sizing import size_positions


def et(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="America/New_York").tz_convert("UTC")


@pytest.mark.parametrize(
    "created, tau, session",
    [
        ("2024-10-30 16:05:10", "2024-10-30 16:06", "2024-10-31"),  # after-hours: same evening
        ("2024-10-31 07:00:00", "2024-10-31 07:01", "2024-10-31"),  # pre-market
        ("2024-11-01 21:00:00", "2024-11-04 04:00", "2024-11-04"),  # Friday night -> Monday 04:00
        ("2024-11-29 14:00:00", "2024-11-29 14:01", "2024-12-02"),  # after an early close (13:00)
        ("2024-10-31 11:00:00", "2024-10-31 11:01", "2024-10-31"),  # regular session: unchanged
    ],
)
def test_event_time_extended_hours(created, tau, session):
    e = event_time(et(created), extended_hours=True)
    assert e.tau == et(tau)
    assert e.session == pd.Timestamp(session)


def test_regular_rule_unchanged_without_extended_hours():
    e = event_time(et("2024-10-30 16:05:10"))
    assert e.tau == session_open(pd.Timestamp("2024-10-31"))


def test_open_exit_is_first_regular_minute():
    s = pd.Timestamp("2024-10-31")
    assert horizon_exit(s, "open_t0") == session_open(s) + pd.Timedelta(minutes=1)


# ---------------------------------------------------------------- a tiny extended-hours world
@pytest.fixture(scope="module")
def ext_world():
    rng = np.random.default_rng(3)
    minutes = pd.date_range(et("2024-10-30 15:00"), et("2024-10-31 16:10"), freq="1min")
    regular = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in range(60) if (h, m) >= (9, 31)]

    def in_regular(ts):
        return ts.tz_convert("America/New_York").strftime("%H:%M").isin([*regular, "16:00"])

    quotes, bars = [], []
    for sym, p0, live_ext in (("AAA", 100.0, True), ("BBB", 50.0, False), ("SPY", 500.0, True)):
        ts = minutes if live_ext else minutes[in_regular(minutes)]
        mid = p0 * np.exp(np.cumsum(rng.normal(0, 5e-4, len(ts))))
        quotes.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "ts": ts,
                    "bid": mid * 0.9995,
                    "ask": mid * 1.0005,
                    "bid_size": 100.0,
                    "ask_size": 120.0,
                    "n_quotes": 10.0,
                }
            )  # fmt: skip
        )
        bars.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "ts": ts - pd.Timedelta(minutes=1),
                    "open": mid,
                    "high": mid,
                    "low": mid,
                    "close": mid,
                    "volume": 1000.0,
                    "dollar_vol": mid * 1000,
                }
            )  # fmt: skip
        )
    articles = pd.DataFrame(
        {
            "article_id": ["a1", "a2", "a3"],
            "symbol": ["AAA", "AAA", "BBB"],
            "created_at": [et("2024-10-30 16:10"), et("2024-10-31 07:00"), et("2024-10-30 16:10")],
            "headline": ["AAA EPS $1.10 Beats $1.00 Estimate", "AAA Raises Guidance", "BBB EPS $2 Misses $2.10 Estimate"],
            "summary": "",
            "body": "",
            "source": "test",
        }
    )  # fmt: skip
    articles["updated_at"] = articles["created_at"]
    articles["body_usable"] = True
    cfg = RunConfig(name="ext")
    cfg.align.extended_hours = True
    cfg.align.delays_min = [5, 30]
    cfg.align.horizons = ["open_t0", "close_t0"]
    cfg.align.max_quote_age_min = 2
    return articles, pd.concat(quotes), pd.concat(bars), cfg


def test_extended_hours_entry_and_stale_market_filter(ext_world):
    articles, q, b, cfg = ext_world
    events = build_events(articles, extended_hours=True)
    ex = run_extractor(RulesExtractor(), articles)
    panel = build_panel(events, ex, b, q, cfg)
    assert set(panel["symbol"]) == {"AAA"}  # BBB has no after-hours quotes: filtered out
    a1 = panel[panel["event_id"].str.startswith("a1")]
    entry = a1["entry_ts"].dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    assert set(entry) == {"16:16", "16:41"}  # tau 16:11 + 5 / 30 min, in after-hours
    assert (a1["after_close"] == 1).all() and (a1["dvol_since_tau"] > 0).all()
    a2 = panel[panel["event_id"].str.startswith("a2")]
    assert (a2["after_close"] == 0).all() and (a2["overnight"] == 1).all()
    assert (panel["entry_ts"] < panel["exit_ts"]).all()


def test_extended_hours_features_ignore_the_future(ext_world):
    articles, q, b, cfg = ext_world
    events = build_events(articles, extended_hours=True)
    ex = run_extractor(RulesExtractor(), articles)
    base = build_panel(events, ex, b, q, cfg)
    cut = base["entry_ts"].max()
    late_q, late_b = q["ts"] > cut, b["ts"] >= cut
    q2, b2 = q.copy(), b.copy()
    q2.loc[late_q, ["bid", "ask"]] *= 1.3
    b2.loc[late_b, ["close", "volume", "dollar_vol"]] *= 1.3
    other = build_panel(events, ex, b2, q2, cfg)
    feats = feature_columns(base)
    key = ["event_id", "delay_min", "horizon"]
    pd.testing.assert_frame_equal(
        base.set_index(key)[feats].sort_index(), other.set_index(key)[feats].sort_index()
    )


def test_extended_hours_size_cap():
    df = pd.DataFrame({"adv_usd": [1e9, 1e9], "dvol_since_tau": [1e5, 1e5], "overnight": [1.0, 0.0],
                       "sigma_daily": [0.02, 0.02]})  # fmt: skip
    cfg = TradingConfig(cap_ext_dvol_frac=0.05)
    cap = size_positions(df, cfg, edge=None)
    assert cap.iloc[0] == pytest.approx(5_000.0)  # 5% of $100k traded since the news
    assert cap.iloc[1] == pytest.approx(cfg.capital * cfg.cap_capital_frac)


# ---------------------------------------------------------------- calibration, gap, statistics
def test_calibration_finds_burst_and_ignores_closing_cross():
    minutes = pd.date_range(et("2024-10-30 15:10"), et("2024-10-30 17:00"), freq="1min")
    n = pd.Series(3.0, index=minutes)
    n[et("2024-10-30 16:00")] = 5000.0  # closing cross: must not count as news
    n[et("2024-10-30 16:01") : et("2024-10-30 16:02")] = 300.0  # cross spill-over, no baseline
    n[et("2024-10-30 16:06")] = 200.0  # one block print, not sustained
    n[et("2024-10-30 16:12") : et("2024-10-30 16:20")] = 400.0  # the release
    n = n.drop(et("2024-10-30 16:30"))  # minutes without trades count as zero
    qn = pd.DataFrame({"symbol": "AAA", "minute_utc": n.index, "n": n.values})
    ev = pd.DataFrame(
        {
            "symbol": ["AAA"],
            "session": ["after_close"],
            "release_cand_utc": [et("2024-10-30 16:05")],
        }
    )
    out = calibrate_release(ev, qn)
    assert out["release_utc"].iloc[0] == et("2024-10-30 16:12")
    assert out["calib_shift_min"].iloc[0] == 7


def test_gap_model_on_custom_features():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"delay_min": 5, "sue": rng.normal(size=400)})
    df["ar_react"] = 0.01 * df["sue"] + rng.normal(0, 1e-4, 400)
    out = GapModel(features=["sue"]).fit(df).transform(df)
    assert np.allclose(out["expected_react"], df["ar_react"], atol=1e-3)
    assert "gap" not in GapModel(features=[]).fit(df).transform(df).dropna(axis=1).columns


def test_newey_west_and_spanning():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(0.1, 1.0, 4000))
    assert nw_tstat(x) == pytest.approx(0.1 / (1 / np.sqrt(4000)), rel=0.25)
    f = pd.DataFrame({"prev": rng.normal(0, 0.01, 3000)})
    y = pd.Series(0.002 + 0.5 * f["prev"] + rng.normal(0, 0.005, 3000))
    sp = ols_nw(y, f)
    assert sp["alpha"] == pytest.approx(0.002, abs=3e-4) and sp["alpha_t"] > 5


def test_ladder_runs_blocks_on_identical_folds(panel, cfg):
    from newsalpha.config import FeatureBlock
    from newsalpha.evaluation.ablation import run_ladder

    c = cfg.model_copy(deep=True)
    c.model.kind = "ridge"
    base = ["ar_react", "pre_runup", "spread_bps_entry", "horizon_days", "log_delay"]
    c.model.blocks = {
        "price": FeatureBlock(features=base),
        "price_text": FeatureBlock(
            features=[*base, "direction", "eps_surprise", "gap"],
            gap_features=["direction", "eps_surprise"],
        ),
    }
    res, preds = run_ladder(panel, c)
    assert [b["block"] for b in res["blocks"]] == ["price", "price_text"]
    assert res["blocks"][1]["vs_prev"] == "price"
    a, b = preds["price"], preds["price_text"]
    assert a[["event_id", "delay_min", "horizon", "fold_start"]].equals(
        b[["event_id", "delay_min", "horizon", "fold_start"]]
    )


# ---------------------------------------------------------------- short-only, Rule 201
def _rows(**kw):
    base = {
        "pred": [-0.02, 0.02, -0.02],
        "sigma_hat": 0.01,
        "price": 50.0,
        "adv_usd": 1e8,
        "sigma_daily": 0.02,
        "spread_bps_entry": 5.0,
        "avg_exit_spread_bps": 5.0,
        "horizon_days": 0.0,
        "overnight": 0.0,
        "entry_bid": 49.99,
        "entry_ask": 50.01,
        "ssr": [0.0, 0.0, 1.0],
    }
    base.update(kw)
    return pd.DataFrame(base)


def test_short_only_variant_and_rule201():
    from newsalpha.config import TradingConfig
    from newsalpha.trading.rules import decide

    ls = decide(_rows(), TradingConfig(variant="long_short_hedged", kappa=0.0))
    assert list(ls["side"]) == [-1, 1, 0]  # the flagged short is skipped
    so = decide(_rows(), TradingConfig(variant="short_only_hedged", kappa=0.0))
    assert list(so["side"]) == [-1, 0, 0]
    off = decide(_rows(), TradingConfig(variant="long_short_hedged", kappa=0.0, rule201=False))
    assert list(off["side"]) == [-1, 1, -1]


def _closes(*pairs):
    d, c = zip(*pairs, strict=True)
    return np.array(d, dtype="datetime64[ns]"), np.array(c, dtype=float)


def _entries(*s):
    return pd.Series(pd.to_datetime([et(x) for x in s]))


def test_rule201_extended_hours_prices_do_not_trigger():
    from newsalpha.features.panel import rule201_flag

    closes = _closes(("2024-10-29", 100.0), ("2024-10-30", 100.0))
    bars = pd.DataFrame({"ts": [et("2024-10-30 16:31")], "close": [80.0]})  # after-hours crash
    flag = rule201_flag(_entries("2024-10-30 16:33"), closes, bars)
    assert list(flag) == [0.0]  # an after-hours drop is not a regular-hours trigger


def test_rule201_carries_over_to_the_next_day_including_premarket():
    from newsalpha.features.panel import rule201_flag

    # 10-30 closes 15% below 10-29: triggered on 10-30, binds 10-30 after the close and 10-31
    closes = _closes(("2024-10-29", 100.0), ("2024-10-30", 85.0), ("2024-10-31", 86.0))
    e = _entries("2024-10-30 16:05", "2024-10-31 07:00", "2024-10-31 16:30", "2024-11-01 07:00")
    assert list(rule201_flag(e, closes, None)) == [1.0, 1.0, 1.0, 0.0]


def test_rule201_regular_hours_bars_before_entry_only():
    from newsalpha.features.panel import rule201_flag

    closes = _closes(("2024-10-29", 100.0), ("2024-10-30", 95.0))
    bars = pd.DataFrame(
        {
            "ts": [et("2024-10-30 10:00"), et("2024-10-30 11:00")],
            "close": [89.0, 80.0],  # 10:00 is before the first entry; 11:00 after it
        }
    )
    e = _entries("2024-10-30 10:30", "2024-10-30 09:45")
    assert list(rule201_flag(e, closes, bars)) == [1.0, 0.0]
    assert list(rule201_flag(e, closes, bars.iloc[1:])) == [0.0, 0.0]  # 80 not known yet

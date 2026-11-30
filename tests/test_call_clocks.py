"""Earnings-call clocks: a return may only count as post-call if it starts after the call
ended; and two methods must agree before a field is trusted."""

import numpy as np
import pandas as pd
import pytest

from newsalpha.data.sources.calls import CallsData, call_text
from newsalpha.evaluation import clocks
from newsalpha.evaluation.reliability import ensemble, opposite_cases, reliability_table

D0, D1 = pd.Timestamp("2024-03-05"), pd.Timestamp("2024-03-06")


def et(day: pd.Timestamp, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day.date()} {hhmm}", tz="America/New_York").tz_convert("UTC")


def minute_path(day: pd.Timestamp, start: str, end: str, price) -> pd.DataFrame:
    ts = pd.date_range(et(day, start), et(day, end), freq="1min", inclusive="left")
    return pd.DataFrame({"ts": ts, "close": [price(t) for t in ts]})


def one_call(start: str, minutes: int, key: int = 1, sym: str = "AAA") -> dict:
    s = et(D0, start)
    return {
        "keydevid": key, "permno": 10 + key, "symbol": sym, "day0": D0, "day1": D1,
        "call_start_utc": s, "call_end_utc": s + pd.Timedelta(minutes=minutes),
        "timing": "intraday" if "09:30" <= start < "16:00" else
        ("before_open" if start < "09:30" else "after_close"),
    }  # fmt: skip


def bars_for(sym: str, price) -> pd.DataFrame:
    b = pd.concat(
        [minute_path(D0, "04:00", "20:00", price), minute_path(D1, "04:00", "20:00", price)]
    )
    return b.assign(day0=D0, symbol=sym, volume=100)


def test_intraday_call_separates_the_two_clocks():
    # 100 until the call starts at 11:00, jumps to 110 during the call, 121 from the next day
    start, end = et(D0, "11:00"), et(D0, "12:00")

    def price(t):
        return 100.0 if t <= start else (110.0 if t < et(D1, "04:00") else 121.0)

    calls = pd.DataFrame([one_call("11:00", 60)])
    r = clocks.clock_returns(calls, bars_for("AAA", price), allowance_min=15).iloc[0]
    assert r["ts_S"] == start + pd.Timedelta(minutes=1)  # strictly after the start
    assert r["ts_A"] == end + pd.Timedelta(minutes=16)  # strictly after end + 15 min
    assert r["ts_E"] == et(D1, "15:59")
    assert r["r_S"] == pytest.approx(100 * np.log(121 / 110))
    assert r["r_A"] == pytest.approx(100 * np.log(121 / 110))
    # the jump happened at the first bar after the start, so S already sits on 110
    assert r["d_SA"] == pytest.approx(0)


def test_move_during_the_call_is_not_post_call():
    # price drifts up through the call: S sees the drift, A does not
    def price(t):
        if t < et(D0, "11:00"):
            return 100.0
        if t < et(D0, "12:00"):
            return 100.0 + 10.0 * (t - et(D0, "11:00")) / pd.Timedelta(hours=1)
        return 110.0

    calls = pd.DataFrame([one_call("11:00", 60)])
    r = clocks.clock_returns(calls, bars_for("AAA", price), allowance_min=15).iloc[0]
    assert r["r_A"] == pytest.approx(0)
    assert r["r_S"] > 9 and r["d_SA"] == pytest.approx(r["r_S"])


def test_after_close_call_maps_both_clocks_to_the_next_open():
    calls = pd.DataFrame([one_call("17:00", 60)])
    r = clocks.clock_returns(calls, bars_for("AAA", lambda t: 50.0), allowance_min=15).iloc[0]
    assert r["ts_S"] == r["ts_A"] == et(D1, "09:30")
    assert bool(r["same_anchor"]) and r["d_SA"] == 0


def test_no_price_after_the_call_means_no_label():
    # a call that ends after the close of the day after: nothing left to measure
    late = one_call("15:30", 60 * 24 + 20)
    r = clocks.clock_returns(pd.DataFrame([late]), bars_for("AAA", lambda t: 50.0)).iloc[0]
    assert not np.isnan(r["r_S"]) and np.isnan(r["r_A"]) and not r["ok"]


def test_previous_close_clock_adds_up():
    def price(t):
        return 100.0 if t < et(D0, "11:00") else 110.0

    calls = pd.DataFrame([one_call("11:30", 30)])
    daily = pd.DataFrame({"permno": [11, 11], "date": [D0, D1], "ret": [0.21, 0.0]})
    r = clocks.clock_returns(calls, bars_for("AAA", price), 15, daily).iloc[0]
    assert r["r_L"] == pytest.approx(100 * np.log(1.21))
    assert r["d_LS"] + r["d_SA"] + r["r_A"] == pytest.approx(r["r_L"])


def many_calls(n: int = 240, seed: int = 0):
    """Calls whose score moves the price DURING the call and not afterwards."""
    rng = np.random.default_rng(seed)
    calls, bars = [], []
    for k in range(n):
        sym, z = f"S{k:03d}", rng.normal()
        c = one_call("11:00", 60, key=k, sym=sym) | {
            "permno": k % 40,
            "score": z,
            "noise": rng.normal(),
        }
        during, after = 0.02 * z, 0.01 * rng.normal()

        def price(t, during=during, after=after):
            if t <= et(D0, "11:00"):
                return 100.0
            if t < et(D0, "12:30"):
                return 100.0 * np.exp(during)
            return 100.0 * np.exp(during + after)

        calls.append(c)
        bars.append(bars_for(sym, price))
    return pd.DataFrame(calls), pd.concat(bars, ignore_index=True)


def test_localization_puts_the_association_inside_the_call():
    calls, bars = many_calls()
    # S is the bar just after the start, already at the new level: move the start anchor one
    # bar earlier by starting the call a minute late in the price path instead
    calls["call_start_utc"] -= pd.Timedelta(minutes=2)
    r = clocks.clock_returns(calls, bars, 15).merge(calls[["keydevid", "score", "noise"]])
    loc = clocks.localize(r[r["ok"]], ["score", "noise"], n_boot=200).set_index("score")
    assert loc.loc["score", "b_SA"] == pytest.approx(2.0, abs=0.05)  # 2 pp per SD, in the call
    assert loc.loc["score", "b_A_lo"] < 0 < loc.loc["score", "b_A_hi"]  # nothing left after
    assert abs(loc.loc["score", "share_after_call_%"]) < 15
    assert abs(loc.loc["noise", "b_SA"]) < 0.5
    table = clocks.reassignment_table(r)
    assert table.loc[table["sample"] == "all", "sign_flips_%"].iloc[0] > 20
    grid = clocks.allowance_table(calls, bars, grid=(0, 60))
    assert list(grid["allowance_min"]) == [0, 60] and (grid["calls"] == len(calls)).all()


def test_card_is_written_from_the_team_tables(tmp_path):
    calls, bars = many_calls(80)
    raw = tmp_path / "raw"
    (raw / "intraday_1m").mkdir(parents=True)
    (tmp_path / "processed").mkdir()
    c = calls.assign(transcriptid=calls["keydevid"] + 1000, time_missing=False, audiolengthsec=3600)
    c[["keydevid", "transcriptid", "permno", "call_start_utc", "audiolengthsec", "time_missing"]].to_parquet(raw / "calls.parquet")  # fmt: skip
    c.assign(in_databento=True)[["keydevid", "symbol", "day0", "day1", "in_databento"]].to_parquet(raw / "call_symbols.parquet")  # fmt: skip
    bars.rename(columns={"ts": "ts_event"}).drop(columns="day0").to_parquet(raw / "intraday_1m" / f"day0={D0.date()}.parquet")  # fmt: skip
    tone = pd.DataFrame({"transcriptid": c["transcriptid"]})
    for part in ("mgmt_prepared", "mgmt_answers", "analyst_questions"):
        tone[f"{part}_tone"] = (
            c["score"].to_numpy() if part == "mgmt_answers" else c["noise"].to_numpy()
        )
    tone.to_parquet(tmp_path / "processed" / "finbert_call_tone.parquet")

    loaded = CallsData(tmp_path).calls()
    assert set(loaded["timing"]) == {"intraday"} and len(loaded) == 80
    path = clocks.run_clock_card(tmp_path, tmp_path / "card", n_boot=50)
    text = path.read_text()
    assert "tone_mgmt_answers" in text and "Proxy-aligned association" in text
    assert (tmp_path / "card" / "clock_localization.csv").exists()


def test_call_text_keeps_each_question_with_its_answer():
    comp = pd.DataFrame(
        {
            "transcriptid": 7,
            "componentorder": [0, 1, 2, 3, 4, 5],
            "transcriptcomponenttypeid": [1, 2, 7, 3, 4, 4],
            "componenttext": ["Welcome.", "Record quarter.", "First question.", "Are you cutting guidance?", "Yes.", "For the full year."],
            "speakertypename": ["Operator", "Executives", "Operator", "Analysts", "Executives", "Executives"],
            "section": ["presentation", "presentation", "qa", "qa", "qa", "qa"],
        }
    )  # fmt: skip
    t = call_text(comp).iloc[0]
    assert t["prepared"] == "Record quarter." and t["n_pairs"] == 1
    assert t["qa"] == "Q: Are you cutting guidance?\n\nA: Yes.\n\nA: For the full year."


def test_reliability_flags_a_field_the_methods_read_differently():
    rng = np.random.default_rng(1)
    n = 300
    truth = rng.normal(size=n)
    ids = [f"a{i}" for i in range(n)]

    def method(noise_tone: float, seed: int) -> pd.DataFrame:
        g = np.random.default_rng(seed)
        return pd.DataFrame(
            {
                "article_id": ids,
                "direction": np.sign(truth + 0.2 * g.normal(size=n)),
                "tone": truth + noise_tone * g.normal(size=n),
                "magnitude": g.integers(1, 6, size=n).astype(float),  # pure method noise
            }
        )

    ext = {"m1": method(0.2, 1), "m2": method(0.2, 2), "m3": method(0.2, 3)}
    t = reliability_table(ext).set_index("field")
    assert t.loc["tone", "spearman_mean"] > 0.9 and t.loc["tone", "text_share"] > 0.9
    assert t.loc["magnitude", "spearman_mean"] < 0.2
    assert t.loc["direction", "exact_agree_%"] > 70 and t.loc["direction", "opposite_%"] > 0
    assert len(opposite_cases(ext)) == round(t.loc["direction", "opposite_%"] * n / 100)
    e = ensemble(ext, "tone")
    assert np.corrcoef(e, truth)[0, 1] > max(
        np.corrcoef(m["tone"], truth)[0, 1] for m in ext.values()
    )

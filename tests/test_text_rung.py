"""The text rung: press-release text from EDGAR, point-in-time text features, entry at the
open, and the calibrated trade filter."""

import numpy as np
import pandas as pd
import pytest

from newsalpha.align import build_events
from newsalpha.config import ExtractionConfig, RunConfig, TradingConfig
from newsalpha.data.prep import press_release as prs
from newsalpha.data.sources.wrds_earnings import WrdsEarningsSource
from newsalpha.extraction.base import ArticleText, run_extractor
from newsalpha.extraction.llm import LLMExtractor, format_user_message
from newsalpha.extraction.rules import RulesExtractor
from newsalpha.extraction.schema import RawExtraction, finalize
from newsalpha.features.panel import TEXT_FEATURES, build_panel
from newsalpha.models.calibrate import add_error_bands, coverage_table
from newsalpha.models.walkforward import predict_oos
from newsalpha.pipeline import build_run_panel, run
from newsalpha.trading.rules import decide
from test_extended_hours import et, ext_world  # noqa: F401  (shared tiny extended-hours world)

PROSE = (
    "<p>ACME Corp today reported record third-quarter revenue.</p>"
    "<p>&#8220;Demand was strong across every segment and we are raising our full-year "
    "outlook,&#8221; said Jane Doe, chief executive officer. The company now expects revenue "
    "growth of 12% to 14%, up from 9% to 11%, on a growing backlog.</p>"
)
NUMBERS = (
    "<table><tr><td>Revenue</td><td>$1,234.5</td><td>$1,100.2</td></tr>"
    "<tr><td>Net income</td><td>210.4</td><td>(180.9)</td></tr>"
    "<tr><td>EPS</td><td>$1.10</td><td>$0.95</td></tr></table>"
)
LAYOUT = "<table><tr><td><p>Outlook: management sees continued margin expansion next year.</p></td></tr></table>"


def submission(*docs: tuple[str, str, str]) -> str:
    return "<SEC-DOCUMENT>\n" + "".join(
        f"<DOCUMENT>\n<TYPE>{t}\n<SEQUENCE>1\n<FILENAME>{f}\n<TEXT>\n{body}\n</TEXT>\n</DOCUMENT>\n"
        for t, f, body in docs
    )


# ---------------------------------------------------------------- EDGAR parsing
def test_html_to_text_keeps_language_and_drops_number_tables():
    text = prs.html_to_text(f"<html><style>p{{}}</style>{PROSE}{NUMBERS}{LAYOUT}</html>")
    assert "raising our full-year outlook" in text and "“Demand was strong" in text
    assert "1,234.5" not in text  # the number table is gone
    assert "continued margin expansion" in text  # a table used for layout is kept
    assert "<" not in text and "p{}" not in text


def test_press_release_is_the_ex99_exhibit():
    sub = submission(
        ("8-K", "form8k.htm", "<p>Item 2.02 Results of Operations.</p>"),
        ("EX-99.2", "slides.htm", f"<p>Supplemental slides.</p>{PROSE}"),
        ("EX-99.1", "pr.htm", PROSE),
        ("GRAPHIC", "logo.jpg", "begin 644 logo.jpg"),
    )
    text = prs.press_release_from_submission(sub)
    assert text.startswith("ACME Corp today reported") and "Supplemental" not in text
    assert prs.press_release_from_submission(submission(("8-K", "a.htm", PROSE))) is None
    assert prs.press_release_from_submission(submission(("EX-99.1", "pr.pdf", PROSE))) is None
    assert (
        prs.press_release_from_submission(submission(("EX-99.1", "pr.htm", "<p>See PDF.</p>")))
        is None
    )


FEED = {
    "form": ["8-K", "4", "8-K", "8-K"],
    "items": ["2.02,9.01", "", "5.02", "2.02"],
    "accessionNumber": ["0000001-24-000010", "0000001-24-000009", "0000001-24-000008", "0000001-24-000002"],
    "acceptanceDateTime": ["2024-10-30T20:05:31.000Z", "2024-10-29T21:00:00.000Z",
                           "2024-09-01T12:00:00.000Z", "2024-07-30T20:06:10.000Z"],
}  # fmt: skip


def test_filings_table_and_matching_by_acceptance_time():
    f = prs.filings_table(FEED).assign(cik=1)
    assert list(f["accession"]) == ["0000001-24-000010", "0000001-24-000002"]  # Item 2.02 8-Ks only
    events = pd.DataFrame(
        {
            "event_id": ["q3", "q2", "other"],
            "cik": [1, 1, 1],
            "k8_utc": pd.to_datetime(
                ["2024-10-30 20:05:00", "2024-07-30 20:06:10", "2024-05-01 20:00:00"], utc=True
            ),
        }
    )
    m = prs.match_filings(events, f).set_index("event_id")
    assert m.loc["q3", "accession"] == "0000001-24-000010"
    assert m.loc["q2", "accession"] == "0000001-24-000002"
    assert "other" not in m.index  # no filing within 90 seconds: no guess


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status
        self.text = payload if isinstance(payload, str) else ""

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


class FakeSession:
    """Serves one company: a recent feed, one older page, and the filings' text files."""

    def __init__(self):
        self.urls: list[str] = []

    def get(self, url, timeout=0):
        self.urls.append(url)
        if url.endswith("CIK0000000001.json"):
            recent = {k: v[:3] for k, v in FEED.items()}
            page = {"name": "CIK0000000001-submissions-001.json", "filingTo": "2024-08-15"}
            return FakeResponse({"filings": {"recent": recent, "files": [page]}})
        if url.endswith("submissions-001.json"):
            return FakeResponse({k: v[3:] for k, v in FEED.items()})
        if url.endswith("0000001-24-000010.txt"):
            return FakeResponse(submission(("EX-99.1", "pr.htm", PROSE)))
        if url.endswith("0000001-24-000002.txt"):
            return FakeResponse(submission(("8-K", "a.htm", "<p>No exhibit.</p>")))
        return FakeResponse("", status=404)


@pytest.fixture
def earnings_root(tmp_path):
    (tmp_path / "interim").mkdir()
    (tmp_path / "raw" / "wrds_earnings").mkdir(parents=True)
    pd.DataFrame(
        {
            "event_id": ["q3", "q2", "q1"],
            "permno": [10001, 10001, 10001],
            "k8_utc": pd.to_datetime(
                ["2024-10-30 20:05:31", "2024-07-30 20:06:10", None], utc=True
            ),
        }
    ).to_parquet(tmp_path / "interim" / "earnings_events.parquet")
    pd.DataFrame(
        {"permno": [10001], "cik": ["0000000001"], "linkdt": ["2000-01-01"], "linkenddt": [None]}
    ).to_parquet(tmp_path / "raw" / "wrds_earnings" / "ccm_cik.parquet")
    return tmp_path


def test_fetch_press_releases_pages_the_feed_and_resumes(earnings_root):
    session = FakeSession()
    out = prs.fetch_press_releases(earnings_root, prs.Edgar(session, sleep=0)).set_index("event_id")
    assert out.loc["q3", "text"].startswith("ACME Corp today reported")
    assert out.loc["q2", "text"] == "" and out.loc["q2", "accession"] == "0000001-24-000002"
    assert "q1" not in out.index  # never matched to an 8-K: nothing to fetch
    assert any(u.endswith("submissions-001.json") for u in session.urls)  # older page was read
    again = FakeSession()
    prs.fetch_press_releases(earnings_root, prs.Edgar(again, sleep=0))
    assert again.urls == []  # everything is cached: no request at all


def test_source_attaches_text_and_its_clock(earnings_root):
    prs.fetch_press_releases(earnings_root, prs.Edgar(FakeSession(), sleep=0))
    src = WrdsEarningsSource.__new__(WrdsEarningsSource)  # skip the TAQ-dependent constructor
    src.root = earnings_root
    src.events = pd.DataFrame(
        {
            "event_id": ["q3", "q2"],
            "symbol": ["ACME", "ACME"],
            "pends": pd.to_datetime(["2024-09-30", "2024-06-30"]),
            "release_utc": pd.to_datetime(["2024-10-30 20:01:00", "2024-07-30 20:02:00"], utc=True),
        }
    )
    for clock, ready in (("filing", "2024-10-30 20:05:31"), ("release", "2024-10-30 20:01:00")):
        src.cfg = type("C", (), {"text_clock": clock})()
        a = src.articles().set_index("article_id")
        assert a.loc["q3", "body"].startswith("ACME Corp") and a.loc["q2", "body"] == ""
        assert a.loc["q3", "text_available_at"] == pd.Timestamp(ready, tz="UTC")
        assert a.loc["q2", "text_available_at"] == a.loc["q2", "created_at"]  # no text: no wait


# ---------------------------------------------------------------- earnings prompt fields
def test_earnings_prompt_fields_flow_to_extractions(monkeypatch):
    cfg = ExtractionConfig(method="llm", model="m", prompt_version="earnings_v1", max_body_chars=50)
    llm = LLMExtractor(cfg)
    assert "tone" in llm.system_prompt and llm.version.endswith("earnings_v1_b50")
    assert len(format_user_message(ArticleText("h", body="x" * 500), 50)) < 120
    raw = RawExtraction(event_type="earnings", direction=1, tone=0.6, guidance_dir=1)
    f = finalize(pd.DataFrame([{"article_id": "a", **raw.model_dump(mode="json")}]), "llm:x")
    assert f.loc[0, "tone"] == 0.6 and f.loc[0, "guidance_dir"] == 1


# ---------------------------------------------------------------- panel: clocks
def _panel(ext_world, anchor="news", text_at=None):  # noqa: F811
    articles, q, b, cfg = ext_world
    cfg = cfg.model_copy(deep=True)
    cfg.align.entry_anchor = anchor
    cfg.align.delays_min = [2, 5]
    cfg.align.horizons = ["close_t0"]
    arts = articles.copy()
    if text_at is not None:
        arts["text_available_at"] = text_at
    events = build_events(arts, extended_hours=True)
    return build_panel(events, run_extractor(RulesExtractor(), arts), b, q, cfg)


def test_open_anchor_waits_for_the_regular_open(ext_world):  # noqa: F811
    news, at_open = _panel(ext_world), _panel(ext_world, anchor="open")
    hhmm = lambda p: set(p["entry_ts"].dt.tz_convert("America/New_York").dt.strftime("%H:%M"))  # noqa: E731
    assert hhmm(news) == {"16:13", "16:16", "07:03", "07:06"}  # minutes after each release
    assert hhmm(at_open) == {"09:32", "09:35"}  # both releases: the open of 2024-10-31
    k = ["event_id", "delay_min"]
    m = news.merge(at_open, on=k, suffixes=("_n", "_o"))
    # the reaction is still measured from before the news, so it now spans the whole night
    assert not np.allclose(m["ar_react_n"], m["ar_react_o"])
    np.testing.assert_allclose(m["pre_runup_n"], m["pre_runup_o"])
    assert (at_open["entry_ts"] < at_open["exit_ts"]).all()
    assert (m["dvol_since_tau_o"] > m["dvol_since_tau_n"]).all()  # volume since the news, too


def test_text_features_exist_only_once_the_text_is_readable(ext_world):  # noqa: F811
    # a1 is released 16:10 (tau 16:11); its text becomes readable at 16:14:30
    ready = [et("2024-10-30 16:14:30"), et("2024-10-31 07:00"), et("2024-10-30 16:10")]
    p = _panel(ext_world, text_at=ready)
    a1 = p[p["event_id"].str.startswith("a1")].set_index("delay_min")
    assert a1.loc[2, "text_ready"] == 0 and a1.loc[2, TEXT_FEATURES].isna().all()  # entry 16:13
    assert a1.loc[5, "text_ready"] == 1 and a1.loc[5, "eps_surprise"] > 0  # entry 16:16
    assert np.isfinite(a1.loc[2, "ar_react"])  # price features do not depend on the text
    a2 = p[p["event_id"].str.startswith("a2")]
    assert (a2["text_ready"] == 1).all()
    assert "text_ready" not in _panel(ext_world)  # sources without a text clock are unchanged


# ---------------------------------------------------------------- calibrated trade filter
def _preds(n=3000, seed=0, bias=0.0):
    rng = np.random.default_rng(seed)
    entry = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(
        np.sort(rng.uniform(0, 300, n)), unit="D"
    )
    sigma = rng.uniform(0.01, 0.03, n)
    pred = rng.normal(0, 0.002, n)
    return pd.DataFrame(
        {
            "delay_min": 5, "horizon": "t1", "entry_ts": entry, "exit_ts": entry + pd.Timedelta(days=1),
            "fold_start": entry.to_series().dt.tz_localize(None).dt.to_period("M").dt.start_time.dt.tz_localize("UTC").to_numpy(),
            "sigma_daily": sigma, "pred": pred, "target": pred + bias + rng.normal(0, 1, n) * sigma,
            "split": np.where(entry >= pd.Timestamp("2024-07-01", tz="UTC"), "test", "validation"),
        }
    )  # fmt: skip


def test_error_bands_use_only_errors_known_before_the_fold():
    p = _preds()
    banded = add_error_bands(p, 0.6, min_obs=100)
    first = banded["fold_start"] == banded["fold_start"].min()
    assert banded.loc[first, "err_lo"].isna().all()  # no track record yet
    assert (banded["err_lo"].dropna() < 0).all() and (banded["err_hi"].dropna() > 0).all()
    late = banded["fold_start"] >= pd.Timestamp("2024-06-01", tz="UTC")
    changed = p.copy()
    changed.loc[late, "target"] = 9.0  # rewrite the future
    again = add_error_bands(changed, 0.6, min_obs=100)
    early = banded["fold_start"] < pd.Timestamp("2024-06-01", tz="UTC")
    pd.testing.assert_series_equal(banded.loc[early, "err_lo"], again.loc[early, "err_lo"])


def test_bands_are_honest_and_scale_with_volatility():
    banded = add_error_bands(_preds(n=6000), 0.6, min_obs=200)
    cov = coverage_table(banded).set_index("split")
    assert (
        abs(cov.loc["test", "above_lo"] - 0.6) < 0.04
        and abs(cov.loc["test", "below_hi"] - 0.6) < 0.04
    )
    d = banded.dropna(subset=["err_lo"])
    assert np.corrcoef(d["sigma_daily"], -d["err_lo"])[0, 1] > 0.9  # wider band for wilder stocks


def test_band_corrects_a_model_that_overpredicts():
    banded = add_error_bands(_preds(bias=-0.01), 0.5, min_obs=200)  # targets 100 bp below forecasts
    assert (
        banded["err_lo"].dropna().median() < -0.005
    )  # even at p = 0.5 the edge must clear the bias


def _trade_rows(**cols):
    base = {
        "pred": [0.02, -0.02, 0.02], "sigma_hat": 0.01, "price": 50.0,
        "entry_bid": 49.99, "entry_ask": 50.01, "avg_exit_spread_bps": 4.0, "spread_bps_entry": 4.0,
        "sigma_daily": 0.02, "adv_usd": 5e7, "horizon_days": 1.0,
    }  # fmt: skip
    return pd.DataFrame({**base, **cols})


def test_decide_trades_only_what_survives_the_band():
    cfg = TradingConfig(min_prob_profit=0.6)
    d = decide(_trade_rows(err_lo=[-0.005, -0.03, np.nan], err_hi=[0.03, 0.005, np.nan]), cfg)
    assert list(d["trade"]) == [True, True, False]  # the row without a track record is skipped
    tight = decide(_trade_rows(err_lo=[-0.03] * 3, err_hi=[0.03] * 3), cfg)
    assert not tight["trade"].any()  # a 2% forecast does not clear a 3% error band
    legacy = decide(_trade_rows(err_lo=[-0.03] * 3, err_hi=[0.03] * 3), TradingConfig(kappa=0.1))
    assert legacy["trade"].all()  # filter off: the kappa rule, unchanged


def test_pipeline_with_calibrated_filter(tmp_path):
    c = RunConfig(name="calib")
    c.data.root = str(tmp_path / "data")
    c.data.synthetic_symbols, c.data.synthetic_sessions = 12, 90
    c.align.delays_min, c.align.horizons = [5, 30], ["close_t0", "t1"]
    c.model.kind = "ridge"
    c.eval.train_start, c.eval.test_start, c.eval.min_train_events = "2024-01-01", "2024-04-01", 150
    c.trading.min_prob_profit, c.trading.calib_min_obs = 0.55, 30
    panel, _ = build_run_panel(c)
    preds = predict_oos(panel, c, first_test=c.eval.train_start)
    first = preds["fold_start"] == preds["fold_start"].min()
    assert preds.loc[first, "err_lo"].isna().all() and preds.loc[~first, "err_lo"].notna().any()
    report = run(c, tmp_path / "runs")  # the report runs end to end with the filter on
    filtered = report["headline_test"]["long_short_hedged"]["n_trades"]
    c.trading.min_prob_profit, c.trading.kappa = None, 0.0
    unfiltered = run(c, tmp_path / "runs")["headline_test"]["long_short_hedged"]["n_trades"]
    assert 0 < filtered < unfiltered  # the band removes the trades with the thinnest edge


def test_missing_feature_columns_are_treated_as_missing(panel, cfg):
    c = cfg.model_copy(deep=True)
    c.model.features = ["ar_react", "direction", "tone", "guidance_dir"]  # never extracted here
    assert len(predict_oos(panel, c, first_test=c.eval.train_start)) > 0


# ---------------------------------------------------------------- comparing designs
def test_compare_picks_the_winner_on_validation_and_shares_trials(tmp_path):
    from newsalpha.config import FeatureBlock
    from newsalpha.evaluation.compare import ladder_trials
    from newsalpha.pipeline import run_comparison

    def design(name, delays):
        c = RunConfig(name=name)
        c.data.root = str(tmp_path / "data")
        c.data.synthetic_symbols, c.data.synthetic_sessions = 12, 90
        c.align.delays_min, c.align.horizons = delays, ["close_t0", "t1"]
        c.model.kind = "ridge"
        c.model.blocks = {
            "price": FeatureBlock(features=["ar_react", "pre_runup", "quote_imb"]),
            "text": FeatureBlock(
                features=["ar_react", "pre_runup", "quote_imb", "direction", "tone"]
            ),
        }
        c.trading.kappa = 0.0
        c.eval.train_start, c.eval.test_start, c.eval.min_train_events = (
            "2024-01-01",
            "2024-04-01",
            150,
        )
        return c

    a, b = design("fast", [5, 15]), design("slow", [30, 60])
    res = run_comparison([a, b], tmp_path / "runs")
    assert res["n_trials"] == ladder_trials(a) + ladder_trials(b) == 16
    assert len(res["rows"]) == 4 and {r["design"] for r in res["rows"]} == {"fast", "slow"}
    best_val = max(r["val_net_sharpe"] for r in res["rows"])
    assert res["winner"]["val_net_sharpe"] == best_val  # chosen by validation, not by test
    md = (tmp_path / "runs" / "compare_fast_vs_slow" / "comparison.md").read_text()
    assert "Chosen on validation" in md and "(chosen)" in md and "the number to quote" in md

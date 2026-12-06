"""Press-release text: preparation, the dictionary rung, the LLM reader's parsing and caching."""

import json

import pandas as pd
import pytest

from newsalpha.extraction.earnings_text import (
    EarningsRead,
    llm_features,
    parse_json,
    prose,
    run_llm,
)

RELEASE = "\n".join(
    [
        "Exhibit 99.1",
        "ACME Corp Reports Record Third Quarter Results and Raises Full-Year Guidance",
        "Revenue grew strongly as customers expanded orders across every segment this quarter.",
        "Management highlighted an excellent improvement in profitability and cash generation.",
        "Operating income rose on higher volumes, better pricing and disciplined cost control.",
        "The board approved a larger share repurchase program and a higher quarterly dividend.",
        "Net sales 1,234 1,100 12.2% 3,456 3,210 7.7%",
        "The company raised its full-year outlook and expects continued demand next year.",
        "Forward-Looking Statements",
        "This release contains forward-looking statements that involve risks.",
    ]
)


def test_prose_drops_tables_and_boilerplate():
    p = prose(RELEASE)
    assert "Record Third Quarter" in p and "raised its full-year outlook" in p
    assert "1,234" not in p  # number grid
    assert "involve risks" not in p  # safe-harbor boilerplate


def test_parse_json_tolerates_comments_fences_and_trailing_commas():
    raw = '```json\n{"results": 2, // much better\n "reason": "a // b",\n "tone": 1,}\n```'
    assert parse_json(raw) == {"results": 2, "reason": "a // b", "tone": 1}


def test_earnings_read_clips_and_maps_synonyms():
    r = EarningsRead.model_validate(
        {"results": 7, "guidance": "Reaffirmed", "margin_trend": -3, "confidence": 1.4}
    )
    assert (r.results, r.guidance, r.margin_trend, r.confidence) == (2, "maintained", -1, 1.0)
    assert EarningsRead.model_validate({"guidance": "suspended"}).guidance == "withdrawn"
    assert EarningsRead.model_validate({"guidance": "whatever"}).guidance == "not_given"


def test_dictionary_features():
    pytest.importorskip("pysentiment2")
    from newsalpha.extraction.earnings_text import dictionary_features

    f = dictionary_features(pd.Series([RELEASE]))
    assert f.loc[0, "g_raise"] == 1.0 and f.loc[0, "g_lower"] == 0.0
    assert f.loc[0, "w_record"] == 1.0 and f.loc[0, "lm_pos"] > 0


class _FakeLLM:
    model, prompt_version, version = "fake", "earnings_pr_v1", "fake_earnings_pr_v1"

    def __init__(self):
        self.calls = 0

    def read(self, text):
        self.calls += 1
        ans = EarningsRead(results=1, guidance="raised", expected_reaction=2, confidence=0.5)
        return ans, ans.model_dump_json(), 0.1, {"good": 0.9, "raise": 0.8}


def test_run_llm_caches_skips_and_resumes(tmp_path):
    (tmp_path / "interim").mkdir()
    pd.DataFrame(
        {"event_id": ["a", "b"], "text": [RELEASE, "Exhibit 99.1\nslides only"]}
    ).to_parquet(tmp_path / "interim" / "press_releases.parquet")
    llm = _FakeLLM()
    out = run_llm(tmp_path, llm)  # type: ignore[arg-type]
    assert llm.calls == 1  # "b" has too little prose: never sent to the model
    assert list(out["event_id"]) == ["a"]
    assert out.loc[0, "llm_guidance"] == 1.0 and out.loc[0, "llm_score"] == 1.0
    assert out.loc[0, "llm_p_good"] == 0.9 and "llm_p_lower" not in out
    run_llm(tmp_path, llm)  # type: ignore[arg-type]
    assert llm.calls == 1  # everything cached
    lines = (tmp_path / "interim" / "llm_cache" / "fake_earnings_pr_v1.jsonl").read_text()
    assert len(lines.splitlines()) == 2 and json.loads(lines.splitlines()[0])["model"] == "fake"
    assert len(llm_features(tmp_path, "fake_earnings_pr_v1")) == 1


def test_read_llm_refuses_a_model_released_after_test_start(tmp_path):
    from newsalpha.cli import main

    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "data: {root: x}\neval: {test_start: '2024-04-01'}\n"
        "text_llm: {model: m, released: '2024-07-23'}\n"
    )
    with pytest.raises(SystemExit, match="not before eval.test_start"):
        main(["read-llm", "--config", str(cfg)])

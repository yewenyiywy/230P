"""A second reader of the calls: same speaker groups as the FinBERT tone, and an LLM run that
cannot be confused with the press-release run."""

import json

import pandas as pd
import pytest

from newsalpha.extraction import call_text
from newsalpha.extraction.earnings_text import EarningsLLM, run_llm

pytest.importorskip("pysentiment2")


@pytest.fixture
def turns_dir(tmp_path):
    rows = [
        (1, 1, "presentation", "Operator", "Welcome to the call.", 1),
        (
            1,
            2,
            "presentation",
            "Executives",
            "We delivered strong growth and record profit this quarter.",
            1,
        ),
        (1, 3, "presentation", "Executives", "Margins improved again in every segment.", 1),
        (1, 4, "qa", "Analysts", "Why did demand decline, and how large is the impairment?", 1),
        (1, 5, "qa", "Executives", "The decline was a loss of one customer.", 1),
        (1, 6, "qa", "Executives", "Dropped by the cleaner.", 0),
        (
            2,
            1,
            "presentation",
            "Executives",
            "A weak quarter with losses and a difficult outlook.",
            1,
        ),
    ]
    cols = [
        "transcriptid",
        "componentorder",
        "section",
        "speakertypename",
        "text_clean",
        "n_sent_kept",
    ]
    d = tmp_path / "turns_clean"
    d.mkdir()
    pd.DataFrame(rows, columns=cols).to_parquet(d / "year=2024.parquet", index=False)
    return d


def test_groups_are_the_ones_finbert_was_run_on(turns_dir):
    t = call_text.turns(turns_dir)
    assert t.groupby("group").size().to_dict() == {
        "ans": 1,
        "prep": 3,
        "q": 1,
    }  # no operator, no empty turn
    with pytest.raises(FileNotFoundError):
        call_text.turns(turns_dir, years=[2019])


def test_dictionary_tone_by_group(turns_dir):
    tone = call_text.dictionary_tone(call_text.dictionary_counts(turns_dir)).set_index(
        "transcriptid"
    )
    assert tone.loc[1, "lm_prep"] > 0 > tone.loc[1, "lm_q"]
    assert tone.loc[2, "lm_prep"] < 0
    assert pd.isna(tone.loc[2, "lm_ans"])  # call 2 has no answers: missing, not zero
    assert abs(tone.loc[1, "lmw_prep"]) <= abs(tone.loc[1, "lm_prep"])


def test_llm_reads_calls_with_its_own_prompt_and_file(turns_dir, tmp_path, monkeypatch):
    seen = []

    def fake_chat(self, release, task, max_tokens, logprobs=False):
        seen.append((self.source, release, task))
        return {
            "logprobs": {
                "content": [
                    {
                        "top_logprobs": [
                            {"token": "Yes", "logprob": -0.1},
                            {"token": "No", "logprob": -2.4},
                        ]
                    }
                ]
            }
        }

    monkeypatch.setattr(EarningsLLM, "_chat", fake_chat)
    monkeypatch.setattr("newsalpha.extraction.earnings_text.MIN_PROSE", 10)
    llm = EarningsLLM("http://x/v1", "org/Model-7B", source="call", fields=True)
    assert llm.version == "Model-7B_probes_v1_calls" and not llm.fields
    assert EarningsLLM("http://x/v1", "org/Model-7B", fields=False).version == "Model-7B_probes_v1"
    (tmp_path / "interim").mkdir()
    out = run_llm(tmp_path, llm, texts=call_text.prepared_text(turns_dir))
    assert sorted(out["event_id"]) == ["1", "2"] and out["llm_p_good"].between(0.85, 0.95).all()
    assert (tmp_path / "interim" / "text_llm_Model-7B_probes_v1_calls.parquet").exists()
    assert all(s == "call" for s, _, _ in seen) and any(
        "these remarks" in t.lower() for _, _, t in seen
    )
    first = next(r for _, r, _ in seen if "record profit" in r)
    assert (
        "Margins improved" in first and "impairment" not in first
    )  # prepared remarks only, in order
    rec = json.loads(
        (tmp_path / "interim" / "llm_cache" / f"{llm.version}.jsonl").read_text().splitlines()[0]
    )
    assert rec["prompt"] == llm.prompt_version and "p_negative" in rec
    with pytest.raises(ValueError):
        EarningsLLM("http://x/v1", "m", source="transcript")

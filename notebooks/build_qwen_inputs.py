"""The input file of notebooks/qwen_calls_colab.ipynb (licensed text: never commit the output).

    python notebooks/build_qwen_inputs.py <event_panel.parquet> <interim/turns_clean> \\
        <press_releases_ex99_2018_2026.parquet> <results/data/text_llm_..._probes_v1.parquet> <out.parquet>

Rows: the prepared remarks of the calls from July 2023, already cut to what the model reads, and
300 press releases Lex's run read, with his answers, to check the two set-ups give the same numbers.
"""

import hashlib
import sys

import pandas as pd

from newsalpha.extraction import call_text
from newsalpha.extraction.earnings_text import MIN_PROSE, prose

panel = pd.read_parquet(sys.argv[1], columns=["transcriptid", "permno", "call_date"])
sel = panel[panel["call_date"] >= "2023-07-01"]
t = call_text.prepared_text(sys.argv[2], [2023, 2024, 2025, 2026])
t = t.merge(
    sel.assign(event_id=sel["transcriptid"].astype(str))[["event_id", "permno", "call_date"]],
    on="event_id",
)
t["doc"] = t["text"].map(lambda x: prose(x, max_chars=12000))
t = t[t["doc"].str.len() >= MIN_PROSE]
# firms in a fixed shuffled order, each firm's calls together: a run that stops early still has
# complete histories (needed for the change from the previous call) for the firms it reached
h = t["permno"].map(lambda p: int(hashlib.md5(str(p).encode()).hexdigest()[:8], 16))
t = t.assign(_h=h).sort_values(["_h", "call_date"])
t["kind"], t["order"] = "call", range(300, 300 + len(t))

pr = pd.read_parquet(sys.argv[3], columns=["event_id", "text"])
q = pd.read_parquet(sys.argv[4])
pr = pr[pr["event_id"].isin(q["event_id"])].sample(300, random_state=0)
pr["doc"] = pr["text"].map(prose)
pr["kind"], pr["order"] = "release", range(300)
pr = pr.merge(
    q.rename(columns=lambda c: c.replace("llm_p_", "lex_p_")), on="event_id"
)  # Lex's answers, to compare
out = pd.concat(
    [pr.drop(columns="text"), t[["event_id", "kind", "order", "doc"]]], ignore_index=True
)
out.to_parquet(sys.argv[5], index=False, compression="zstd")
print(
    out.groupby("kind").agg(n=("doc", "size"), chars=("doc", lambda s: int(s.str.len().median()))),
    "firms",
    t["permno"].nunique(),
)

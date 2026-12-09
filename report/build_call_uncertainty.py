"""Share of hedging words per call and speaker group, for the design search of build_report.py.

python report/build_call_uncertainty.py <interim/turns_clean> <handoff>/data/call_uncertainty.parquet
"""

import re
import sys

import pandas as pd

from newsalpha.extraction import call_text

# a short hedging list in the spirit of the Loughran-McDonald uncertainty category (the full list is not reachable from here)
U = set(
    [
        "uncertain",
        "uncertainty",
        "uncertainties",
        "may",
        "might",
        "could",
        "possibly",
        "possible",
        "perhaps",
        "maybe",
        "approximately",
        "roughly",
        "depend",
        "depends",
        "dependent",
        "depending",
        "contingent",
        "contingency",
        "unclear",
        "unpredictable",
        "unknown",
        "doubt",
        "doubtful",
        "assume",
        "assumes",
        "assumed",
        "assuming",
        "assumption",
        "assumptions",
        "anticipate",
        "anticipates",
        "anticipated",
        "believe",
        "believes",
        "risk",
        "risks",
        "risky",
        "volatile",
        "volatility",
        "fluctuate",
        "fluctuation",
        "fluctuations",
        "variability",
        "vary",
        "varies",
        "varying",
        "tentative",
        "cautious",
        "caution",
        "pending",
        "predict",
        "prediction",
        "speculative",
        "suggest",
        "suggests",
        "appears",
        "seems",
        "likelihood",
        "probable",
        "probably",
        "exposure",
        "exposures",
        "unforeseen",
        "indefinite",
        "ambiguity",
        "ambiguous",
        "hesitant",
        "unsure",
        "unsettled",
    ]
)
W = re.compile(r"[a-z]+")
t = call_text.turns(sys.argv[1])


def cnt(x):
    ws = W.findall(x.lower())
    return sum(w in U for w in ws), len(ws)


c = pd.DataFrame([cnt(x) for x in t["text_clean"]], index=t.index, columns=["unc", "tok"])
c["transcriptid"], c["group"] = t["transcriptid"], t["group"]
a = c.groupby(["transcriptid", "group"])[["unc", "tok"]].sum().reset_index()
a["unc_share"] = a["unc"] / a["tok"]
a.pivot(index="transcriptid", columns="group", values="unc_share").add_prefix(
    "unc_"
).reset_index().to_parquet(sys.argv[2], index=False)
print(a.groupby("group")["unc_share"].describe().round(4))

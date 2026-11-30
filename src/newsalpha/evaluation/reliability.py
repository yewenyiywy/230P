"""Reliability of extracted fields: does another model read the same number from the text?

A field that changes with the model that produced it is a property of the model as much as
of the text, and any slope estimated on it inherits that choice (Boustanifar and Mansouri
2026, "Same Text, Different Numbers"). Before a field is trusted, at least two methods
score the same articles and this table is read:

    spearman_mean / spearman_min   pairwise rank correlation between methods
    text_share                     mean pairwise Pearson correlation: the share of a
                                   standardized score's variance that the methods have in
                                   common (1 = they agree, 0 = pure method noise)
    exact_agree_%                  for fields with few values (direction, guidance_dir):
                                   share of articles where every method gives the same value
    opposite_%                     share where one method is positive and another negative

`ensemble` is the mean of the standardized scores: the field to use downstream when the
methods are meant to measure one thing.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

FIELDS = ["direction", "confidence", "magnitude", "tone", "guidance_dir", "guidance_change"]


def wide(extractions: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    """article_id x method for one field, articles scored by every method."""
    cols = {
        name: e.drop_duplicates("article_id").set_index("article_id")[field].astype(float)
        for name, e in extractions.items()
        if field in e
    }
    return pd.DataFrame(cols).dropna()


def reliability_table(
    extractions: dict[str, pd.DataFrame], fields: list[str] | None = None
) -> pd.DataFrame:
    rows = []
    for f in fields or FIELDS:
        w = wide(extractions, f)
        if w.shape[1] < 2 or len(w) < 10:
            continue
        rho = [w[a].corr(w[b], method="spearman") for a, b in combinations(w.columns, 2)]
        r = [w[a].corr(w[b]) for a, b in combinations(w.columns, 2)]
        row = {
            "field": f,
            "methods": w.shape[1],
            "articles": len(w),
            "spearman_mean": np.nanmean(rho),
            "spearman_min": np.nanmin(rho),
            "text_share": np.nanmean(r),
            "opposite_%": 100 * ((w > 0).any(axis=1) & (w < 0).any(axis=1)).mean(),
        }
        if w.stack().nunique() <= 5:
            row["exact_agree_%"] = 100 * (w.nunique(axis=1) == 1).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def ensemble(extractions: dict[str, pd.DataFrame], field: str) -> pd.Series:
    """Mean of the methods' standardized scores, on articles every method scored."""
    w = wide(extractions, field)
    sd = w.std(ddof=0)
    return ((w - w.mean()) / sd.where(sd > 0)).mean(axis=1).rename(f"{field}_ensemble")


def opposite_cases(extractions: dict[str, pd.DataFrame], field: str = "direction") -> pd.DataFrame:
    """Articles where the methods point in opposite directions: the set to read by hand."""
    w = wide(extractions, field)
    return w[(w > 0).any(axis=1) & (w < 0).any(axis=1)].reset_index()

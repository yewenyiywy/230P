"""Robustness check for the embedding probe of Section 4.3.3: the same ridge regression with k principal
components per block (embedding level, embedding change), k on a ladder. Not used for any number in the
report; prints one row per k for the period before the test period and for the test period.

Run: python report/embedding_ladder.py <handoff folder>
Needs the same licensed inputs as build_report.py (research panel, dictionary counts, hedging-word shares,
FinBERT call embeddings)."""

import sys
import warnings
from pathlib import Path

import build_report as br
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

KS = [2, 5, 10, 20, 40, 80, 160]


def main() -> None:
    warnings.filterwarnings("ignore")
    handoff = Path(sys.argv[1])
    df = pd.read_parquet(handoff / "data" / "event_panel.parquet")
    df["q"] = pd.PeriodIndex(df["call_date"], freq="Q")
    br.TAB.mkdir(exist_ok=True)
    br.FIG.mkdir(exist_ok=True)
    br.portfolio(df)
    ctx = br.design_search(df, handoff)
    if ctx is None:
        return
    d, test = ctx["d"], ctx["test"]
    emb = pd.read_parquet(handoff / "data" / "finbert_call_embeddings.parquet")
    emb = (
        emb[emb["group"] == "mgmt_prepared"]
        .drop(columns=["group", "n_sent"])
        .set_index("transcriptid")
    )
    x = emb.reindex(d["transcriptid"]).to_numpy(float)
    o = d.sort_values(["permno", "call_date"]).index
    xd = pd.DataFrame(x, index=d.index).loc[o]
    near = (
        d.loc[o, "call_date"] - d.loc[o].groupby("permno")["call_date"].shift(1)
    ) <= pd.Timedelta(days=200)
    dx = (
        (xd - xd.groupby(d.loc[o, "permno"]).shift(1))
        .where(near, np.nan)
        .reindex(d.index)
        .to_numpy(float)
    )
    y = (d["r_Af"] - d.groupby("day1")["r_Af"].transform("mean")).clip(-10, 10)
    ok = ~np.isnan(x).any(1) & ~np.isnan(dx).any(1) & y.notna().to_numpy()
    for k in KS:
        d[f"e{k}"] = np.nan
    for qs in pd.period_range("2021Q1", "2026Q4", freq="Q"):
        past = (d["day1"] < qs.start_time - pd.Timedelta(days=5)).to_numpy()
        te = ok & (d["call_date"].dt.to_period("Q") == qs).to_numpy()
        tr = ok & past
        if tr.sum() < 3000 or not te.sum():
            continue
        p1 = PCA(max(KS), random_state=0).fit(x[tr])
        p2 = PCA(max(KS), random_state=0).fit(dx[tr])
        a, b, at, bt = p1.transform(x[tr]), p2.transform(dx[tr]), p1.transform(x[te]), p2.transform(dx[te])  # fmt: skip
        for k in KS:
            f, ft = np.hstack([a[:, :k], b[:, :k]]), np.hstack([at[:, :k], bt[:, :k]])
            mu, sd = f.mean(0), f.std(0)
            d.loc[te, f"e{k}"] = (
                RidgeCV(alphas=np.logspace(1, 5, 9))
                .fit((f - mu) / sd, y[tr])
                .predict((ft - mu) / sd)
            )
    has = d[[f"e{k}" for k in KS] + ["s_fin"]].notna().all(axis=1)

    def row(col: str, mask: pd.Series) -> str:
        ctx["u"][col] = ctx["pct"](col)
        s = ctx["st"](ctx["daily"](col, "r_P", mask, False, False), 1)
        sub = d[mask & d["r_P"].notna()]
        ic = sub.groupby("day1").apply(lambda g: g[col].corr(g["r_P"], method="spearman") if len(g) >= 10 else np.nan).dropna()  # fmt: skip
        return f"{s['bp']:5.0f} bp (t {s['t']:4.1f})  Sharpe {s['sr']:5.2f}  IC {ic.mean():+.3f} (t {br.tstat(ic):4.1f})"

    print(f"calls: before the test period {int((has & ~test).sum())}, test period {int((has & test).sum())}")  # fmt: skip
    print(f"{'signal':32s} | before the test period | test period (first-transcript clock, 10 bp)")
    names = [("s_fin", "plain average of tone changes")]
    names += [(f"e{k}", f"embedding ridge, {k}+{k} components") for k in KS]
    for col, nm in names:
        print(f"{nm:32s} | {row(col, has & ~test)} | {row(col, has & test)}")


if __name__ == "__main__":
    main()

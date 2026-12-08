"""Tables, figures and numbers of report/report.tex, computed from the team's data.

Usage (from the repo root, 230P environment plus matplotlib):
    python report/build_report.py <handoff folder with data/event_panel.parquet> [results/data]

Writes report/tables/*.tex, report/figures/*.pdf and report/numbers.json. Nothing here is typed by
hand into the report: every table is \\input and every figure is drawn from these numbers.
The panel is licensed data and stays outside git; only aggregates are written.

Part 1  the tone-change long-short portfolio, with one shortcut removed at a time
Part 2  what the profit is made of (explainability): return pieces, legs, speaker groups, quintiles,
        double sorts on the reaction so far, example positions
Part 3  FinBERT, the Loughran-McDonald dictionary and Qwen on the same press releases
Part 4  the release study (results/runs/.../ablation.json): shorts and longs per rung
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsalpha.evaluation.metrics import deflated_sharpe  # noqa: E402

HERE = Path(__file__).resolve().parent
TAB, FIG = HERE / "tables", HERE / "figures"
TEST, VAL = pd.Timestamp("2024-04-01"), pd.Timestamp("2020-01-01")
GROUPS = {"prepared remarks": "d_tone_prep", "answers": "d_tone_ans", "analyst questions": "d_tone_q"}
N_TRIALS = 30  # signal x horizon x period combinations tried in the first write-up, see section 3.5
BLUE, ORANGE, AQUA, INK, GREY, LIGHT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e5e5ea"
NUM: dict = {}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c7c7cc", "axes.linewidth": 0.6, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": GREY, "text.color": INK,
    "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "figure.dpi": 150,
})  # fmt: skip


# ---------------------------------------------------------------------------------- helpers
def winsor(s: pd.Series, p: float = 0.01) -> pd.Series:
    lo, hi = s.quantile([p, 1 - p])
    return s.clip(lo, hi)


def trailing(df: pd.DataFrame, col: str, fn, days: int = 90, min_obs: int = 200) -> pd.Series:
    """fn of `col` over the calls dated in the `days` before each call's own day (never the same day)."""
    v = df[["call_date", col]].dropna().sort_values("call_date")
    dates = v["call_date"].to_numpy()
    vals = v[col].to_numpy()
    out = {}
    for day in np.unique(df["call_date"].to_numpy()):
        lo, hi = np.searchsorted(dates, day - np.timedelta64(days, "D")), np.searchsorted(dates, day)
        out[day] = fn(vals[lo:hi]) if hi - lo >= min_obs else np.nan
    return df["call_date"].map(out)


def trailing_z(df: pd.DataFrame, col: str) -> pd.Series:
    return ((df[col] - trailing(df, col, np.mean)) / trailing(df, col, np.std)).clip(-4, 4)


def trailing_positions(df: pd.DataFrame, sig: str) -> pd.Series:
    lo = trailing(df, sig, lambda x: np.quantile(x, 0.2))
    hi = trailing(df, sig, lambda x: np.quantile(x, 0.8))
    pos = pd.Series(0.0, index=df.index)
    pos[df[sig] >= hi] = 1.0
    pos[df[sig] <= lo] = -1.0
    return pos


def quarter_positions(df: pd.DataFrame, sig: str) -> pd.Series:
    """The first write-up's rule: breakpoints of the previous calendar quarter."""
    pos = pd.Series(0.0, index=df.index)
    bp = df.groupby("q")[sig].quantile([0.2, 0.8]).unstack()
    for q, g in df.groupby("q"):
        if q - 1 not in bp.index or bp.loc[q - 1].isna().any():
            continue
        pos.loc[g.index[g[sig] >= bp.loc[q - 1, 0.8]]] = 1.0
        pos.loc[g.index[g[sig] <= bp.loc[q - 1, 0.2]]] = -1.0
    pos[df[sig].isna()] = 0.0
    return pos


def daily_ls(df, mask, pos, ret, matched=False, min_calls=5) -> pd.Series:
    """Long-minus-short return in bps per exit day; both legs must be present that day."""
    d = df[mask].assign(pos=pos[mask])
    d = d[d[ret].notna()]
    d = d[d.groupby("day1")[ret].transform("count") >= min_calls]
    d = d[d["pos"] != 0]
    keys = ["day1", "timing"] if matched else ["day1"]
    cell = d.groupby([*keys, "pos"])[ret].mean().unstack()
    if not {-1.0, 1.0} <= set(cell.columns):
        return pd.Series(dtype=float)
    cell = cell.dropna(subset=[-1.0, 1.0])
    ls = (cell[1.0] - cell[-1.0]) * 100
    return ls.groupby("day1").mean() if matched else ls


def tstat(x: pd.Series) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 else float("nan")


def stats(ls: pd.Series) -> dict:
    if len(ls) < 20:
        return {"days": len(ls)}
    years = (ls.index.max() - ls.index.min()).days / 365.25
    ann = np.sqrt(len(ls) / years)
    return {
        "days": len(ls), "gross": ls.mean(), "t": tstat(ls), "hit": 100 * (ls > 0).mean(),
        "sr0": ls.mean() / ls.std(ddof=1) * ann, "sr10": (ls - 20).mean() / ls.std(ddof=1) * ann,
        "sr20": (ls - 40).mean() / ls.std(ddof=1) * ann, "dsr10": deflated_sharpe(ls - 20, N_TRIALS),
        "dsr20": deflated_sharpe(ls - 40, N_TRIALS), "breakeven": ls.mean() / 2,
    }  # fmt: skip


def bt(s: dict) -> str:
    return f"{s['gross']:.0f} ({s['t']:.1f})" if "gross" in s else "--"


def table(name: str, header: list[str], rows: list[list], align: str, pre: str = "") -> None:
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", *([pre] if pre else []), " & ".join(header) + " \\\\", "\\midrule"]
    lines += [(" & ".join(str(c) for c in r) + " \\\\") if r != "mid" else "\\midrule" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fe_ols(d, y, xs, fe="day1"):
    """OLS with day fixed effects; t-statistics clustered by firm and by day (Cameron, Gelbach, Miller)."""
    d = d.dropna(subset=[y, *xs, fe, "permno"])
    d = d[d.groupby(fe)[y].transform("size") > 1]
    yv = (d[y] - d.groupby(fe)[y].transform("mean")).to_numpy(float)
    xv = (d[xs] - d.groupby(fe)[xs].transform("mean")).to_numpy(float)
    inv = np.linalg.pinv(xv.T @ xv)
    b = inv @ xv.T @ yv
    e = yv - xv @ b

    def meat(g):
        s = pd.DataFrame(xv * e[:, None]).groupby(g.to_numpy()).sum().to_numpy()
        return s.T @ s

    g1, g2 = d["permno"], d[fe].astype(str)
    v = inv @ (meat(g1) + meat(g2) - meat(g1.astype(str) + "|" + g2)) @ inv
    return pd.Series(b, xs), pd.Series(b / np.sqrt(np.clip(np.diag(v), 0, None)), xs), len(d)


# ---------------------------------------------------------------------------------- part 1
def portfolio(df: pd.DataFrame) -> dict:
    z = lambda s: (s - s.mean()) / s.std(ddof=0)  # noqa: E731
    df["sig_orig"] = pd.concat(
        [winsor(df[k].astype(float)).groupby(df["q"]).transform(z) for k in GROUPS.values()], axis=1
    ).mean(axis=1, skipna=False)
    for k in GROUPS.values():
        df["z_" + k] = trailing_z(df, k)
    df["sig"] = df[["z_" + k for k in GROUPS.values()]].mean(axis=1, skipna=False)
    df["r_A_w"] = winsor(df["r_A"].astype(float))
    po, pr = quarter_positions(df, "sig_orig"), trailing_positions(df, "sig")
    df["pos"] = pr
    periods = {"val": (df["call_date"] >= VAL) & (df["call_date"] < TEST), "test": df["call_date"] >= TEST,
               "all": df["call_date"] >= VAL}  # fmt: skip
    steps = [
        ("0", "As first reported", po, "r_A_w", False),
        ("1", "Raw returns (P\\&L not winsorised)", po, "r_A", False),
        ("2", "Signal scaled on the trailing 90 days", pr, "r_A", False),
        ("3", "Entry only once the scored transcript exists", pr, "r_Af", False),
        ("4", "Legs matched on call timing", pr, "r_Af", True),
    ]
    res = {k: {p: stats(daily_ls(df, m, pos, ret, mt)) for p, m in periods.items()} for k, _, pos, ret, mt in steps}
    NUM["steps"] = res
    table("audit", ["", "Specification", "2020-01 to 2024-03", "2024-04 to 2026-11", "All", "SR$_{10}$", "DSR$_{10}$", "Break-even"],
          [[k, lab, bt(res[k]["val"]), bt(res[k]["test"]), bt(res[k]["all"]), f"{res[k]['all']['sr10']:.2f}",
            f"{res[k]['all']['dsr10']:.2f}", f"{res[k]['all']['breakeven']:.0f}"] for k, lab, *_ in steps], "clrrrrrr")  # fmt: skip

    # figure: the five specifications, validation next to test
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    x = np.arange(len(steps))
    for off, p, col, lab in [(-0.19, "val", GREY, "2020-01 to 2024-03"), (0.19, "test", BLUE, "2024-04 to 2026-11")]:
        v = [res[k][p]["gross"] for k, *_ in steps]
        ax.bar(x + off, v, 0.34, color=col, label=lab)
        for xi, vi in zip(x + off, v, strict=True):
            ax.text(xi, vi + 2, f"{vi:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, ["0  as first\nreported", "1  raw\nreturns", "2  trailing\nscaling", "3  strict\ntranscript clock", "4  legs matched\non timing"])
    ax.set_ylabel("long-short return, bps per day")
    ax.set_ylim(0, 122)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=2, fontsize=7.5)
    save(fig, "audit_steps")

    # cumulative long-short return, two clocks
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    a = daily_ls(df, periods["all"], pr, "r_A").cumsum() / 100
    b = daily_ls(df, periods["all"], pr, "r_Af").cumsum() / 100
    ax.plot(a.index, a.values, color=GREY, lw=1.6)
    ax.plot(b.index, b.values, color=BLUE, lw=1.6)
    ax.axvline(TEST, color="#c7c7cc", lw=0.8)
    ax.text(TEST, ax.get_ylim()[1] * 0.97, "  test period", fontsize=7.5, color=GREY, va="top")
    ax.text(a.index[-1], a.values[-1], "  entry 15 min\n  after the call", color=GREY, va="center", fontsize=7.5)
    ax.text(b.index[-1], b.values[-1], "  entry once the scored\n  transcript exists", color=BLUE, va="center", fontsize=7.5)
    ax.set_ylabel("cumulative long-short return, %")
    ax.set_xlim(a.index[0], a.index[-1] + pd.Timedelta(days=620))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2021, 2027)], [str(y) for y in range(2021, 2027)])
    ax.grid(axis="x", visible=False)
    save(fig, "cumulative")
    NUM["cum_end"] = {"loose": float(a.iloc[-1]), "strict": float(b.iloc[-1])}

    # by call timing
    x = df.dropna(subset=["ts_A"])
    final_before = (x["first_final_utc"] <= x["ts_A"]).groupby(x["timing"]).mean()
    prelim_before = (x["first_prelim_utc"] <= x["ts_A"]).groupby(x["timing"]).mean()
    hold = ((x["ts_E"] - x["ts_A"]).dt.total_seconds() / 3600).groupby(x["timing"]).median()
    lag = ((x["ts_Af"] - x["ts_A"]).dt.total_seconds() / 3600).groupby(x["timing"]).median()
    names = {"before_open": "Before the open", "intraday": "During the session", "after_close": "After the close"}
    rows, tm_res = [], {}
    for tm, lab in names.items():
        m = periods["all"] & (df["timing"] == tm)
        la, st = stats(daily_ls(df, m, pr, "r_A", min_calls=1)), stats(daily_ls(df, m, pr, "r_Af", min_calls=1))
        tm_res[tm] = {"loose": la, "strict": st, "final_before": float(final_before[tm]), "prelim_before": float(prelim_before[tm]),
                      "hold_h": float(hold[tm]), "lag_h": float(lag[tm]), "calls": int((df["timing"] == tm).sum())}  # fmt: skip
        rows.append([lab, f"{tm_res[tm]['calls']:,}", f"{100 * prelim_before[tm]:.0f}\\%", f"{100 * final_before[tm]:.1f}\\%",
                     f"{lag[tm]:.1f}", f"{hold[tm]:.1f}", bt(la), bt(st), f"{st['breakeven']:.0f}"])  # fmt: skip
    NUM["timing"] = tm_res
    NUM["final_before_all"] = float((x["first_final_utc"] <= x["ts_A"]).mean())
    NUM["prelim_before_all"] = float((x["first_prelim_utc"] <= x["ts_A"]).mean())
    table("timing", ["Call timing", "Calls", "Prelim.", "Final", "Lag (h)", "Hold (h)", "Entry $+15$ min", "Strict entry", "Break-even"], rows, "lrrrrrrrr")

    # by year
    rows = []
    for y in range(2020, 2027):
        m = df["call_date"].dt.year == y
        la, st = daily_ls(df, m, pr, "r_A"), daily_ls(df, m, pr, "r_Af")
        rows.append([y, len(st), f"{la.mean():.0f} ({tstat(la):.1f})", f"{st.mean():.0f} ({tstat(st):.1f})"])
    NUM["years_strict_positive"] = int(sum(float(r[3].split()[0]) > 0 for r in rows))
    table("years", ["Year", "Days", "Entry $+15$ min", "Strict entry"], rows, "rrrr")
    return periods


# ---------------------------------------------------------------------------------- part 2
def explain(df: pd.DataFrame, periods: dict) -> None:
    m = periods["all"]
    pr = df["pos"]
    # (a) the piece of the return earned before the scored transcript exists
    c = df[m & df["r_A"].notna() & df["r_Af"].notna()].copy()
    c["wait"] = c["r_A"] - c["r_Af"]
    mm = pd.Series(True, index=c.index)
    parts = {k: daily_ls(c, mm, pr[c.index], k) for k in ["r_A", "wait", "r_Af"]}
    NUM["pieces"] = {k: {"bps": float(v.mean()), "t": tstat(v), "days": len(v)} for k, v in parts.items()}

    # (b) legs against the same-day average of all calls
    rows = []
    for ret, lab in [("r_A", "Entry $+15$ min"), ("r_Af", "Strict entry")]:
        x = df[m & df[ret].notna()].copy()
        x["x"] = x[ret] - x.groupby("day1")[ret].transform("mean")
        g = x[pr[x.index] != 0].assign(pos=pr).groupby(["day1", "pos"])["x"].mean().unstack() * 100
        rows.append([lab, f"{g[1.0].mean():+.1f} ({tstat(g[1.0].dropna()):.1f})", f"{g[-1.0].mean():+.1f} ({tstat(g[-1.0].dropna()):.1f})"])
        NUM[f"legs_{ret}"] = {"long": float(g[1.0].mean()), "short": float(g[-1.0].mean()),
                              "t_long": tstat(g[1.0].dropna()), "t_short": tstat(g[-1.0].dropna())}  # fmt: skip
    table("legs", ["Clock", "Long leg", "Short leg"], rows, "lrr")

    # (c) one speaker group at a time, and leave-one-out
    rows = []
    for lab, k in GROUPS.items():
        p1 = trailing_positions(df, "z_" + k)
        others = [f"z_{o}" for o in GROUPS.values() if o != k]
        df["_loo"] = df[others].mean(axis=1, skipna=False)
        p2 = trailing_positions(df, "_loo")
        rows.append([lab.capitalize(), bt(stats(daily_ls(df, m, p1, "r_A"))), bt(stats(daily_ls(df, m, p1, "r_Af"))),
                     bt(stats(daily_ls(df, m, p2, "r_Af")))])  # fmt: skip
    rows += ["mid", ["Average of the three", bt(stats(daily_ls(df, m, pr, "r_A"))), bt(stats(daily_ls(df, m, pr, "r_Af"))), "--"]]
    table("groups", ["Signal built from", "Entry $+15$ min", "Strict entry", "Strict, without this group"], rows, "lrrr")
    zs = ["z_" + k for k in GROUPS.values()]
    b, t, n = fe_ols(df[m], "r_Af", zs)
    NUM["joint_groups"] = {k: [float(b[k]), float(t[k])] for k in zs} | {"n": n}

    # (d) quintiles of the signal: is the relation monotone?
    qs = [trailing(df, "sig", lambda x, p=p: np.quantile(x, p)) for p in (0.2, 0.4, 0.6, 0.8)]
    bucket = sum((df["sig"] > q).astype(float) for q in qs) + 1
    bucket[df["sig"].isna() | qs[0].isna()] = np.nan
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    out = {}
    for off, ret, col, lab in [(-0.19, "r_A", GREY, "entry 15 min after the call"), (0.19, "r_Af", BLUE, "entry once the scored transcript exists")]:
        x = df[m & df[ret].notna()].copy()
        x = x[x.groupby("day1")[ret].transform("count") >= 5]
        x["x"] = (x[ret] - x.groupby("day1")[ret].transform("mean")) * 100
        g = x.assign(b=bucket).dropna(subset=["b"]).groupby(["day1", "b"])["x"].mean().unstack()
        mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
        ax.bar(np.arange(1, 6) + off, mean.values, 0.34, color=col, label=lab, yerr=se.values, error_kw={"lw": 0.8, "ecolor": INK, "capsize": 1.5})
        out[ret] = {"mean": [float(v) for v in mean.values], "se": [float(v) for v in se.values]}
    NUM["quintiles"] = out
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(1, 6), ["1\nmost negative\ntone change", "2", "3", "4", "5\nmost positive\ntone change"])
    ax.set_ylabel("post-call return minus the\nsame-day average, bps")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "quintiles")

    # (e) is it the reaction so far in disguise? spread within terciles of the pre-entry reaction and of SUE
    rows = []
    for var, lab in [("pre_A", "Reaction before entry"), ("sue_std", "Earnings surprise (to 2025)")]:
        terc = df.groupby("q")[var].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if s.notna().sum() >= 30 else np.nan)
        cells = []
        for k in (0, 1, 2):
            ls = daily_ls(df, m & (terc == k), pr, "r_Af", min_calls=1)
            cells.append(f"{ls.mean():.0f} ({tstat(ls):.1f})")
        rows.append([lab, *cells])
    table("double_sort", ["Sorted first on", "Low third", "Middle third", "High third"], rows, "lrrr")
    # how much of the signal do numbers and the reaction explain?
    d = df[m].dropna(subset=["sig", "pre_A", "sue_std", "tone_prep"]).copy()
    for k in ["pre_A", "sue_std", "tone_prep"]:
        d[k + "_z"] = d.groupby("q")[k].transform(lambda s: (winsor(s) - winsor(s).mean()) / winsor(s).std(ddof=0))
    xm = np.column_stack([np.ones(len(d)), d[["pre_A_z", "sue_std_z"]].to_numpy()])
    beta = np.linalg.lstsq(xm, d["sig"].to_numpy(), rcond=None)[0]
    resid = d["sig"].to_numpy() - xm @ beta
    NUM["signal_r2_numbers"] = float(1 - resid.var() / d["sig"].var(ddof=0))
    NUM["signal_corr"] = {k: float(d["sig"].corr(d[k], method="spearman")) for k in ["pre_A", "sue_std", "tone_prep"]}
    d["sig_resid"] = resid
    b, t, n = fe_ols(d.assign(s=(d["sig"] - d["sig"].mean()) / d["sig"].std(), r=resid / resid.std()), "r_Af", ["r"])
    b0, t0, _ = fe_ols(d.assign(s=(d["sig"] - d["sig"].mean()) / d["sig"].std()), "r_Af", ["s"])
    NUM["resid_slope"] = {"raw": [float(b0.iloc[0]), float(t0.iloc[0])], "resid": [float(b.iloc[0]), float(t.iloc[0])], "n": n}

    # (f) reasons per position: the last exit day with at least three positions on each side
    x = df[(pr != 0) & df["r_Af"].notna()]
    cnt = x.groupby(["day1", "pos"]).size().unstack().dropna()
    day = cnt[(cnt[1.0] >= 3) & (cnt[-1.0] >= 3)].index.max()
    g = x[x["day1"] == day].sort_values("sig")
    g = pd.concat([g.head(3), g.tail(3)])
    rows = [[r.symbol, "Short" if r.pos < 0 else "Long", f"{r.z_d_tone_prep:+.2f}", f"{r.z_d_tone_ans:+.2f}", f"{r.z_d_tone_q:+.2f}",
             f"{r.sig:+.2f}", f"{r.pre_A:+.1f}", f"{r.r_Af:+.2f}", f"{r.pos * r.r_Af:+.2f}"] for r in g.itertuples()]  # fmt: skip
    NUM["example_day"] = str(pd.Timestamp(day).date())
    table("reasons", ["Stock", "Side", "$z^{\\text{prep}}$", "$z^{\\text{ans}}$", "$z^{\\text{q}}$", "Signal $s$", "Reaction so far (\\%)",
                      "$r^{A_f}$ (\\%)", "Position return (\\%)"], rows, "llrrrrrrr")  # fmt: skip


# ---------------------------------------------------------------------------------- part 3
def readers(df: pd.DataFrame, qdir: Path) -> None:
    q = pd.read_parquet(next(qdir.glob("text_llm_*probes*.parquet")))
    lm = pd.read_parquet(qdir / "text_dictionary.parquet")
    c = df.merge(q, on="event_id").merge(lm[["event_id", "lm_tone"]], on="event_id")
    c["qwen_net"] = c["llm_p_good"] - c["llm_p_negative"]
    c["qwen_guid"] = c["llm_p_raise"] - c["llm_p_lower"]
    c = c.dropna(subset=["tone_prn", "tone_prq", "lm_tone", "qwen_net", "sue_std"])
    s = {"FinBERT, narrative": "tone_prn", "FinBERT, management quotes": "tone_prq", "Dictionary (LM) tone": "lm_tone",
         "Qwen, good minus negative": "qwen_net", "Qwen, P(beat)": "llm_p_beat", "Qwen, guidance raised minus lowered": "qwen_guid",
         "Earnings surprise (SUE)": "sue_std"}  # fmt: skip
    NUM["readers_n"] = {"all": len(c), "test": int((c["call_date"] >= TEST).sum()), "first": str(c["call_date"].min().date()),
                        "last": str(c["call_date"].max().date()), "press_before_entry": float(c["press_before_entry"].mean())}  # fmt: skip
    corr = c[list(s.values())].corr(method="spearman")
    NUM["agree"] = {"finbert_qwen": float(corr.loc["tone_prn", "qwen_net"]), "finbert_lm": float(corr.loc["tone_prn", "lm_tone"]),
                    "qwen_lm": float(corr.loc["qwen_net", "lm_tone"]), "quotes_qwen": float(corr.loc["tone_prq", "qwen_net"]),
                    "qwen_beat_sue": float(corr.loc["llm_p_beat", "sue_std"]), "finbert_sue": float(corr.loc["tone_prn", "sue_std"])}  # fmt: skip
    short = ["FinBERT\nnarrative", "FinBERT\nquotes", "Dictionary\ntone", "Qwen\ngood - neg.", "Qwen\nP(beat)", "Qwen\nguidance", "SUE"]
    fig, ax = plt.subplots(figsize=(4.9, 3.9))
    im = ax.imshow(corr.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#519ced", "#0e3d7e"]), vmin=0, vmax=1)
    for i in range(len(s)):
        for j in range(len(s)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if corr.values[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(s)), [x.replace("\n", " ") for x in short], fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(s)), [x.replace("\n", " ") for x in short], fontsize=7)
    ax.grid(visible=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    del im
    save(fig, "agreement")

    zq = lambda v: (v - v.mean()) / v.std(ddof=0)  # noqa: E731
    for k in [*s.values(), "pre_A", "d_tone_prep", "tone_prep"]:
        c[k + "_z"] = c.groupby("q")[k].transform(zq)
    rows, out = [], {}
    for lab, k in s.items():
        cells = []
        for nm, sub in [("all", c), ("test", c[c["call_date"] >= TEST])]:
            for y in ["d_LS", "r_A"]:
                b, t, n = fe_ols(sub, y, [k + "_z"])
                cells.append(f"{b.iloc[0]:+.2f} ({t.iloc[0]:.1f})")
                out[f"{k}|{nm}|{y}"] = [float(b.iloc[0]), float(t.iloc[0]), n]
        rows.append([lab, *cells])
        if lab.startswith("Qwen, guidance"):
            rows.append("mid")
    NUM["readers"] = out
    table("readers", ["Score", "Release reaction $d^{LS}$", "After the call $r^{A}$", "Release reaction $d^{LS}$", "After the call $r^{A}$"], rows, "lrrrr",
          pre="& \\multicolumn{2}{c}{All events, 2018--2025} & \\multicolumn{2}{c}{Test period, April 2024 on} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
    b, t, n = fe_ols(c, "r_A", ["qwen_net_z", "tone_prq_z", "tone_prep_z", "d_tone_prep_z", "sue_std_z", "pre_A_z"])
    NUM["press_vs_call"] = {k: [float(b[k]), float(t[k])] for k in b.index} | {"n": n}
    b, t, n = fe_ols(c[c["call_date"] >= TEST], "r_A", ["qwen_net_z", "tone_prq_z", "tone_prep_z", "d_tone_prep_z", "sue_std_z", "pre_A_z"])
    NUM["press_vs_call_test"] = {k: [float(b[k]), float(t[k])] for k in b.index} | {"n": n}


# ---------------------------------------------------------------------------------- first write-up
def first_writeup(handoff: Path) -> None:
    """Sanket's association tables (results/assoc_*.csv), reformatted; no number is recomputed here."""
    def cell(v):
        if not isinstance(v, str):
            return "" if pd.isna(v) else str(v)
        b, t = v.replace("(", "").replace(")", "").split()
        return f"{float(b):+.2f} ({float(t):.1f})"

    loc = pd.read_csv(handoff / "results" / "assoc_localisation.csv").set_index("score")
    names = {"sue_std": "Earnings surprise (SUE)", "tone_prn": "Press release: narrative tone", "tone_prq": "Press release: quote tone",
             "tone_prep": "Call: prepared-remarks tone", "tone_ans": "Call: answers tone", "tone_q": "Call: analyst-question tone",
             "d_tone_prep": "Change in prepared-remarks tone", "d_tone_ans": "Change in answers tone", "d_tone_q": "Change in question tone",
             "gap_prep_minus_press": "Call minus press-release tone"}  # fmt: skip
    rows = []
    for k, lab in names.items():
        rows.append([lab, *[cell(loc.loc[k, c]) for c in ["d_LS", "d_SA", "r_A", "car_5", "car_20"]]])
        if k in ("sue_std", "tone_prq", "tone_q", "d_tone_q"):
            rows.append("mid")
    table("localisation", ["Score", "$d^{LS}$: release to call start", "$d^{SA}$: during call", "$r^{A}$: after call", "$+5$ days", "$+20$ days"], rows, "lrrrrr")
    NUM["localisation"] = {k: {c: loc.loc[k, c] for c in ["d_LS", "d_SA", "r_A", "car_5", "car_20"]} | {"n": int(loc.loc[k, "n"])} for k in names}
    lad = pd.read_csv(handoff / "results" / "assoc_ladder.csv")
    lad = lad[lad["target"] == "r_A"]
    labs = ["M1: numbers, reaction, controls", "M2: + press-release tone", "M3: + call tone", "M4: + change in call tone"]
    rows = [[lab, f"{r['within_R2_%']:.2f}", *[cell(r[c]) for c in ["tone_prn", "tone_prq", "tone_prep", "d_tone_prep", "d_tone_ans", "d_tone_q"]]]
            for lab, (_, r) in zip(labs, lad.iterrows(), strict=True)]  # fmt: skip
    NUM["ladder_n"] = int(lad["n"].iloc[0])
    table("ladder", ["Model", "$R^2$ (\\%)", "Press narrative", "Press quotes", "Prepared tone", "$\\Delta$ prepared", "$\\Delta$ answers", "$\\Delta$ questions"], rows, "lrrrrrrr")
    rob = pd.read_csv(handoff / "results" / "assoc_robustness.csv").set_index("sample")
    keep = {"all, r_A": "All events", "strict clock (after final transcript), r_Af": "Strict clock: entry after the final transcript",
            "press filed before entry only, r_A": "Press release filed before entry", "2020+, r_A": "2020 onward",
            "test period >= 2024-04, r_A": "April 2024 onward", "pre-open calls, r_A": "Calls before the open",
            "after-close calls, r_A": "Calls after the close"}  # fmt: skip
    table("robust", ["Sample", "Events", "$\\Delta$ prepared-remarks tone"], [[lab, f"{int(rob.loc[k, 'n']):,}", cell(rob.loc[k, "d_tone_prep"])] for k, lab in keep.items()], "lrr")


# ---------------------------------------------------------------------------------- part 4
def release_study(run: Path) -> None:
    r = json.loads((run / "ablation.json").read_text())
    d = pd.DataFrame([{"block": b["block"], **x} for b in r["blocks"] for x in b["decay"]])
    order = [b["block"] for b in r["blocks"]]
    sh = d[d["variant"] == "short_only_hedged"].pivot(index="delay_min", columns="block", values="gross_bps")[order]
    ns = d[d["variant"] == "short_only_hedged"].pivot(index="delay_min", columns="block", values="n_trades")[order]
    ls = d[d["variant"] == "long_short_hedged"].pivot(index="delay_min", columns="block", values="gross_bps")[order]
    nl = d[d["variant"] == "long_short_hedged"].pivot(index="delay_min", columns="block", values="n_trades")[order]
    lg = ((ls * nl) - (sh * ns)) / (nl - ns)  # the long leg, implied by the two variants sharing their shorts
    lg = lg.drop(columns=order[0])
    NUM["release"] = {"short_mean": {k: float(v) for k, v in sh.mean().items()}, "long_mean": {k: float(v) for k, v in lg.mean().items()},
                      "long_min": float(lg.min().min()), "long_max": float(lg.max().max()), "long_cells": int(lg.size), "long_neg": int((lg < 0).sum().sum())}  # fmt: skip
    names = {"B_drift": "No information\n(drift only)", "B0_price": "B0\nprices", "B1_price_numbers": "B1\n+ surprise",
             "B2_text_dictionary": "B2\n+ dictionary", "B3_llm": "B3\n+ LLM"}  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    for i, k in enumerate(order):
        ax.plot([i - 0.12] * 2, [sh[k].min(), sh[k].max()], color=BLUE, lw=1.2, alpha=0.45)
        ax.plot(i - 0.12, sh[k].mean(), "o", color=BLUE, ms=6, mec="white", mew=1.2, label="shorts" if i == 0 else None)
        ax.text(i - 0.12, sh[k].max() + 5, f"{sh[k].mean():+.0f}", ha="center", va="bottom", fontsize=7.5)
        if k in lg:
            ax.plot([i + 0.12] * 2, [lg[k].min(), lg[k].max()], color=ORANGE, lw=1.2, alpha=0.45)
            ax.plot(i + 0.12, lg[k].mean(), "s", color=ORANGE, ms=5.5, mec="white", mew=1.2, label="longs (implied)" if i == 1 else None)
            ax.text(i + 0.2, lg[k].mean(), f"{lg[k].mean():+.0f}", ha="left", va="center", fontsize=7.5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylim(top=62)
    ax.set_xticks(range(len(order)), [names.get(k, k) for k in order])
    ax.set_ylabel("return per trade at bid/ask, bps")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "release_legs")


def main() -> None:
    handoff = Path(sys.argv[1])
    qdir = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "results" / "data"
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    df = pd.read_parquet(handoff / "data" / "event_panel.parquet")
    df["q"] = pd.PeriodIndex(df["call_date"], freq="Q")
    NUM["panel"] = {"calls": len(df), "firms": int(df["permno"].nunique()), "with_rA": int(df["r_A"].notna().sum()),
                    "with_signal": int(df[list(GROUPS.values())].notna().all(axis=1).sum()),
                    "first": str(df["call_date"].min().date()), "last": str(df["call_date"].max().date()),
                    "sd": {k: float(df[k].std()) for k in ["d_LS", "d_SA", "r_A", "r_Af"]}}  # fmt: skip
    periods = portfolio(df)
    NUM["positions"] = {"all": int((df.loc[periods["all"], "pos"] != 0).sum()), "test": int((df.loc[periods["test"], "pos"] != 0).sum())}
    explain(df, periods)
    readers(df, qdir)
    first_writeup(handoff)
    runs = sorted((HERE.parent / "results" / "runs").glob("wrds_earnings_baseline_*"))
    if runs:
        release_study(runs[-1])
    (HERE / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(json.dumps(NUM, indent=1, default=float))


if __name__ == "__main__":
    main()

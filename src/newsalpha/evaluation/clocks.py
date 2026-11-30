"""Clock card: from which price may a return count as "after the call"?

A score computed from a whole call cannot exist before the call ends. A return that starts
earlier mixes the market's reaction during the call into the thing the score is supposed to
predict. Following Ma, Koa, Liu and Huang (2026, "When Does 'Post-Call' Begin?"), every call
gets three returns to the same end price P_E (last regular-session trade of the session after
the call day):

    r_L   from the close before the call day        event window; contains the press release
    r_S   from the first regular-session bar that starts after the call START
    r_A   from the first regular-session bar that starts after the call END + allowance

All are 100 x log returns, so the pieces add: r_L = d_LS + d_SA + r_A. Only r_A can be earned
by someone who read the whole call. For any call-level score z, an OLS slope on z splits the
same way (same rows, same controls): b_L = b_LS + b_SA + b_A, which shows where in time the
association sits.

r_L needs daily returns (close to close over the call day and the next session); without
them the card reports S and A only. Prices are trade bars, not quotes: these are labels for
measuring association, not fills, and the card says nothing about costs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from newsalpha import calendar as cal

ALLOWANCES = (0, 15, 30, 60, 120)


def _sessions(days: pd.Series) -> pd.DataFrame:
    """Regular-session open and close (UTC) for each distinct day; non-sessions dropped."""
    rows = []
    for d in pd.unique(days):
        d = pd.Timestamp(d)
        if cal.is_session(d):
            rows.append({"day": d, "open": cal.session_open(d), "close": cal.session_close(d)})
    return pd.DataFrame(rows, columns=["day", "open", "close"])


def clock_returns(
    calls: pd.DataFrame,
    bars: pd.DataFrame,
    allowance_min: float = 15,
    daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per call with r_S, r_A, d_SA (and r_L, d_LS when `daily` is given).

    calls: keydevid, permno, symbol, day0, day1, call_start_utc, call_end_utc.
    bars:  day0, symbol, ts (bar start, UTC), close.
    A call without a regular-session bar after an anchor and before the end price gets NaN
    for that clock; `ok` marks calls with both S and A.
    """
    ses = _sessions(pd.concat([calls["day0"], calls["day1"]]))
    c = calls.merge(ses.add_suffix("0"), left_on="day0", right_on="day0", how="inner")
    c = c.merge(ses.add_suffix("1"), left_on="day1", right_on="day1", how="inner")
    c["ready_utc"] = c["call_end_utc"] + pd.Timedelta(minutes=allowance_min)

    b = bars.merge(
        c[["keydevid", "day0", "symbol", "open0", "close0", "open1", "close1"]],
        on=["day0", "symbol"],
    )
    regular = ((b["ts"] >= b["open0"]) & (b["ts"] < b["close0"])) | (
        (b["ts"] >= b["open1"]) & (b["ts"] < b["close1"])
    )
    b = b[regular].sort_values(["keydevid", "ts"])
    last = b[b["ts"] >= b["open1"]].groupby("keydevid").tail(1)
    end = last.set_index("keydevid")[["ts", "close"]].rename(columns={"ts": "ts_E", "close": "P_E"})

    def anchor(after: pd.Series, name: str) -> pd.DataFrame:
        x = b.merge(after.rename("after"), left_on="keydevid", right_index=True)
        x = x[x["ts"] > x["after"]].groupby("keydevid").head(1)
        return x.set_index("keydevid")[["ts", "close"]].rename(
            columns={"ts": f"ts_{name}", "close": f"P_{name}"}
        )

    idx = c.set_index("keydevid")
    out = idx[["permno", "symbol", "day0", "day1", "timing", "call_start_utc", "ready_utc"]]
    out = out.join(end).join(anchor(idx["call_start_utc"], "S")).join(anchor(idx["ready_utc"], "A"))
    for k in ("S", "A"):
        # an anchor that is the end bar itself leaves no return to measure
        ok = out[f"ts_{k}"] < out["ts_E"]
        out[f"r_{k}"] = (100 * np.log(out["P_E"] / out[f"P_{k}"])).where(ok)
    out["d_SA"] = out["r_S"] - out["r_A"]
    out["same_anchor"] = out["ts_S"] == out["ts_A"]
    out["ok"] = out["r_S"].notna() & out["r_A"].notna()
    if daily is not None:
        d = daily.assign(lr=np.log1p(daily["ret"].astype(float)))
        two = pd.concat(
            [out.reset_index()[["keydevid", "permno", day]].rename(columns={day: "date"})
             for day in ("day0", "day1")]
        )  # fmt: skip
        got = two.merge(d, on=["permno", "date"]).groupby("keydevid")["lr"].agg(["sum", "count"])
        out["r_L"] = (100 * got["sum"]).where(got["count"] == 2)
        out["d_LS"] = out["r_L"] - out["r_S"]
    return out.reset_index()


def reassignment(r: pd.DataFrame, a: str = "S", b: str = "A") -> dict:
    """How much the target changes when the return starts at clock b instead of a."""
    x = r[[f"r_{a}", f"r_{b}"]].dropna()
    ra, rb = x[f"r_{a}"], x[f"r_{b}"]
    if len(x) < 10:
        return {"from": a, "to": b, "calls": len(x)}
    nz = (ra != 0) & (rb != 0)
    rel_a = pd.qcut(ra.rank(method="first"), 5, labels=False)
    rel_b = pd.qcut(rb.rank(method="first"), 5, labels=False)
    cuts = np.quantile(rb, [0.2, 0.4, 0.6, 0.8])
    diff = (ra - rb).abs()
    return {
        "from": a,
        "to": b,
        "calls": len(x),
        "spearman": ra.corr(rb, method="spearman"),
        "mean_abs_diff_pp": diff.mean(),
        "median_abs_diff_pp": diff.median(),
        "sign_flips_%": 100 * (np.sign(ra[nz]) != np.sign(rb[nz])).mean(),
        "quintile_moves_%": 100 * (rel_a != rel_b).mean(),
        f"fixed_{b}_quintile_moves_%": 100
        * (np.searchsorted(cuts, ra) != np.searchsorted(cuts, rb)).mean(),
    }


def reassignment_table(r: pd.DataFrame) -> pd.DataFrame:
    pairs = [("S", "A")] + ([("L", "S"), ("L", "A")] if "r_L" in r else [])
    rows = [reassignment(r, a, b) | {"sample": "all"} for a, b in pairs]
    for timing, g in r.groupby("timing"):
        rows.append(reassignment(g, "S", "A") | {"sample": timing})
    return pd.DataFrame(rows)


def allowance_table(
    calls: pd.DataFrame, bars: pd.DataFrame, grid: tuple[float, ...] = ALLOWANCES
) -> pd.DataFrame:
    """Sensitivity of the S -> A reassignment to the processing allowance."""
    rows = []
    for m in grid:
        rows.append({"allowance_min": m} | reassignment(clock_returns(calls, bars, m), "S", "A"))
    return pd.DataFrame(rows).drop(columns=["from", "to"])


def _design(df: pd.DataFrame, score: str, controls: list[str]) -> np.ndarray:
    z = (df[score] - df[score].mean()) / df[score].std(ddof=0)
    quarter = pd.PeriodIndex(df["day0"], freq="Q").astype(str)
    fe = pd.get_dummies(
        pd.DataFrame({"q": quarter, "t": df["timing"].to_numpy()}), drop_first=True, dtype=float
    )
    cols = [np.ones(len(df)), z.to_numpy(), *[df[k].to_numpy(float) for k in controls]]
    return np.column_stack([*cols, fe.to_numpy()])


def localize(
    r: pd.DataFrame,
    scores: list[str],
    controls: list[str] | None = None,
    n_boot: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """Slope of each return piece on each standardized score: where does the association sit?

    One common sample per score (rows with the score, the controls and every clock). Year-
    quarter and call-timing dummies. Slopes are percentage points per standard deviation of
    the score. The interval is a 95% percentile bootstrap that resamples firms (permno), so
    it respects repeated calls by the same company; it is given for the part after the call
    (b_A), the only part a reader of the whole call could trade on.
    """
    controls = controls or []
    pieces = [k for k in ("d_LS", "d_SA", "r_A") if k in r]
    rng = np.random.default_rng(seed)
    rows = []
    for s in scores:
        df = r.dropna(subset=[s, *controls, *pieces]).reset_index(drop=True)
        if len(df) < 50 or df[s].std(ddof=0) == 0:
            rows.append({"score": s, "calls": len(df)})
            continue
        x, y = _design(df, s, controls), df[pieces].to_numpy(float)
        beta = np.linalg.lstsq(x, y, rcond=None)[0][1]
        firm = df["permno"].to_numpy()
        firms = np.unique(firm)
        where = {f: np.flatnonzero(firm == f) for f in firms}
        draws = np.empty(n_boot)
        j = pieces.index("r_A")
        for i in range(n_boot):
            take = np.concatenate([where[f] for f in rng.choice(firms, len(firms))])
            draws[i] = np.linalg.lstsq(x[take], y[take, j], rcond=None)[0][1]
        lo, hi = np.quantile(draws, [0.025, 0.975]) if n_boot else (np.nan, np.nan)
        row = {"score": s, "calls": len(df), "firms": len(firms)}
        row |= {f"b_{p.removeprefix('r_').removeprefix('d_')}": b for p, b in zip(pieces, beta, strict=True)}  # fmt: skip
        row |= {"b_total": beta.sum(), "b_A_lo": lo, "b_A_hi": hi}
        row["share_after_call_%"] = 100 * beta[j] / beta.sum() if beta.sum() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def attrition(calls: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    steps = [
        ("calls with a start time", len(calls)),
        ("call day and next day are sessions", len(r)),
        ("price after the call start (S)", int(r["r_S"].notna().sum())),
        ("price after the call end + allowance (A)", int(r["ok"].sum())),
    ]
    if "r_L" in r:
        steps.append(("daily returns for both days (L)", int((r["ok"] & r["r_L"].notna()).sum())))
    return pd.DataFrame(steps, columns=["stage", "calls"])


def _md(df: pd.DataFrame) -> str:
    def cell(v) -> str:
        if isinstance(v, float | np.floating):
            return "" if np.isnan(v) else f"{v:.3f}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * df.shape[1]
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, *body])


def write_clock_card(
    out_dir: str | Path,
    calls: pd.DataFrame,
    r: pd.DataFrame,
    allowance_min: float,
    grid: pd.DataFrame,
    loc: pd.DataFrame,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "attrition": attrition(calls, r),
        "reassignment": reassignment_table(r),
        "allowance": grid,
        "localization": loc,
    }
    for name, t in tables.items():
        t.to_csv(out / f"clock_{name}.csv", index=False)
    has_l = "r_L" in r
    text = f"""# Clock card: earnings calls

| Field | This study |
|---|---|
| Claim | Proxy-aligned association. Not a trading result: prices are trade bars, no costs. |
| Input | The whole call (prepared remarks and Q&A) and scores computed from it. |
| Completion evidence | Call start time + recording length. No per-sentence times and no transcript publication time are available, so true readiness is not observed. |
| Allowance | {allowance_min:g} minutes after the recording ends (grid below). |
| Label start | S: close of the first regular-session minute bar starting after the call start. A: the same rule after the call end + allowance.{" L: close of the session before the call day (daily returns)." if has_l else ""} |
| End price | Last regular-session trade of the session after the call day. |
| Model clock | Each score names its own model and training cutoff; see the run config. |

## Sample

{_md(tables["attrition"])}

## How much the target changes with the clock

{_md(tables["reassignment"])}

For calls after the close, S and A are the same next-morning bar, so the two returns are
equal by construction.

## Sensitivity to the allowance (S to A)

{_md(grid)}

## Where the association sits

Slope of each piece of the return on each score (percentage points per standard deviation
of the score; year-quarter and call-timing dummies; same rows for every piece). `b_A` is the
part after the call; its interval resamples firms.

{_md(loc)}
"""
    path = out / "clock_card.md"
    path.write_text(text)
    return path


def run_clock_card(
    root: str | Path, out_dir: str | Path | None = None, allowance_min: float = 15,
    n_boot: int = 500,
) -> Path:  # fmt: skip
    """Build the card from the team's call tables, with FinBERT tone and SUE as the scores."""
    from newsalpha.data.sources.calls import SUE, CallsData

    data = CallsData(root)
    calls = data.calls()
    bars = data.bars(calls["day0"])
    r = clock_returns(calls, bars, allowance_min, data.daily())
    tone = data.tone()
    extra = [k for k in SUE if k in calls]
    r = r.merge(calls[["keydevid", "transcriptid", *extra]], on="keydevid").merge(
        tone, on="transcriptid", how="left"
    )
    scores = [k for k in tone.columns if k != "transcriptid"] + [k for k in extra if k == "sue_std"]
    loc = localize(r[r["ok"]], scores, n_boot=n_boot)
    grid = allowance_table(calls, bars)
    return write_clock_card(
        out_dir or Path(root) / "runs" / "clock_card", calls, r, allowance_min, grid, loc
    )

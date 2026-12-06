"""The benchmark ladder: does each rung add out-of-sample value after costs?

Every block in `cfg.model.blocks` is run on the SAME panel, the SAME walk-forward folds
and the SAME model class; only the feature set changes. Per block:

    rank IC per session (validation / test): mean and Newey-West t
    the pre-registered strategy (eval.primary_delay_min, eval.primary_horizon), after costs
    the strategy chosen on validation (best net Sharpe), scored once on test
    versus the previous block: the paired daily IC difference (NW t) and a spanning
    regression of this block's daily strategy return on the previous block's and on
    the Fama-French factors; a significant intercept = value the previous rung lacked.

The deflated Sharpe counts every (block, delay, horizon) combination as a trial.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from newsalpha.config import RunConfig
from newsalpha.evaluation.attribution import drift_by_delay, selection_value
from newsalpha.evaluation.metrics import strategy_metrics
from newsalpha.extraction.schema import OPTIONAL_TEXT_FIELDS
from newsalpha.models.walkforward import predict_oos
from newsalpha.trading.backtest import backtest

# Text columns that exist only if an extractor filled them (or the source has a text clock);
# a block may list them and run without them (walk-forward treats them as missing).
OPTIONAL_PANEL_FEATURES = (*OPTIONAL_TEXT_FIELDS, "text_ready")


# ---------------------------------------------------------------- statistics
def nw_tstat(x: pd.Series, lags: int = 5) -> float:
    """t-statistic of the mean with Newey-West (Bartlett) standard errors."""
    x = pd.Series(x).dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(var / n)) if var > 0 else float("nan")


def ols_nw(y: pd.Series, X: pd.DataFrame, lags: int = 5) -> dict[str, float]:
    """OLS with an intercept; returns the intercept, its NW t and R^2."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(d) < 30:
        return {"alpha": float("nan"), "alpha_t": float("nan"), "r2": float("nan"), "n": len(d)}
    Y = d["y"].to_numpy()
    Z = np.column_stack([np.ones(len(d)), d.drop(columns="y").to_numpy()])
    beta, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    u = Y - Z @ beta
    n = len(Y)
    S = (Z * u[:, None]).T @ (Z * u[:, None]) / n
    for k in range(1, lags + 1):
        G = (Z[k:] * u[k:, None]).T @ (Z[:-k] * u[:-k, None]) / n
        S += (1 - k / (lags + 1)) * (G + G.T)
    Q = np.linalg.pinv(Z.T @ Z / n)
    V = Q @ S @ Q / n
    r2 = 1 - (u @ u) / ((Y - Y.mean()) @ (Y - Y.mean())) if Y.std() > 0 else float("nan")
    return {
        "alpha": float(beta[0]),
        "alpha_t": float(beta[0] / math.sqrt(V[0, 0])) if V[0, 0] > 0 else float("nan"),
        "r2": float(r2),
        "n": int(n),
    }


def daily_ic(preds: pd.DataFrame, min_obs: int = 5) -> pd.Series:
    """Spearman IC of pred vs target per session (cross-section of that day's events)."""
    out = {}
    for d, g in preds.groupby("session_date"):
        if len(g) >= min_obs and g["pred"].nunique() > 1 and g["target"].nunique() > 1:
            out[d] = stats.spearmanr(g["pred"], g["target"]).statistic
    return pd.Series(out, dtype=float).sort_index()


def _tc(cfg: RunConfig, variant: str):
    return cfg.trading.model_copy(update={"variant": variant})


def _metrics(trades: pd.DataFrame, daily: pd.Series, n_trials: int) -> dict:
    """strategy_metrics + the t-stat of the annualised Sharpe (SR x sqrt(years))."""
    m = strategy_metrics(trades, daily, n_trials) if len(daily) else {"net_sharpe": float("nan")}
    m["sr_t"] = float(m["net_sharpe"] * np.sqrt(len(daily) / 252)) if len(daily) else float("nan")
    return m


def _sub(preds: pd.DataFrame, d: int, h: str) -> pd.DataFrame:
    return preds[(preds["delay_min"] == d) & (preds["horizon"] == h)]


# ---------------------------------------------------------------- the ladder
def run_ladder(
    panel: pd.DataFrame, cfg: RunConfig, factors: pd.DataFrame | None = None
) -> tuple[dict, dict[str, pd.DataFrame]]:
    if not cfg.model.blocks:
        raise ValueError("model.blocks is empty: nothing to compare")
    tradable = [d for d in cfg.align.delays_min if d >= cfg.eval.min_tradable_delay_min]
    combos = [(d, h) for d in (tradable or cfg.align.delays_min) for h in cfg.align.horizons]
    variants = list(cfg.eval.select_variants or [cfg.trading.variant])
    n_trials = max(cfg.eval.n_trials_logged, len(combos) * len(variants) * len(cfg.model.blocks))
    d0 = cfg.eval.primary_delay_min or combos[0][0]
    h0 = cfg.eval.primary_horizon or combos[0][1]
    first = cfg.eval.first_test or cfg.eval.train_start

    preds_by: dict[str, pd.DataFrame] = {}
    rows, prev = [], None
    for name, block in cfg.model.blocks.items():
        missing = [
            c
            for c in block.features
            if c not in panel and c not in ("gap", "expected_react", *OPTIONAL_PANEL_FEATURES)
        ]
        if missing:
            raise ValueError(f"block {name}: features not in panel: {missing}")
        bcfg = cfg.model_copy(deep=True)
        bcfg.model.features = list(block.features)
        bcfg.model.gap_features = list(block.gap_features)
        preds = predict_oos(panel, bcfg, first_test=first)
        preds_by[name] = preds
        val, test = preds[preds["split"] == "validation"], preds[preds["split"] == "test"]

        # validation selection over all tradable (delay, horizon) and trading variants
        best, best_sr = (*combos[0], variants[0]), -np.inf
        for v in variants:
            for d, h in combos:
                tr, dl = backtest(val, _tc(cfg, v), d, h)
                sr = strategy_metrics(tr, dl, n_trials)["net_sharpe"] if len(dl) else np.nan
                if np.isfinite(sr) and sr > best_sr:
                    best, best_sr = (d, h, v), sr

        rec: dict = {"block": name, "n_features": len(block.features)}
        for split, df in (("val", val), ("test", test)):
            ic = daily_ic(_sub(df, d0, h0))
            rec[f"{split}_ic"] = float(ic.mean()) if len(ic) else float("nan")
            rec[f"{split}_ic_t"] = nw_tstat(ic)
        # pre-registered (d0, h0) for every variant; the first variant feeds the increments
        rec["primary_by_variant"] = {}
        rec["attribution"] = []
        daily = pd.Series(dtype=float)
        for i, v in enumerate(variants):
            tr, dl = backtest(test, _tc(cfg, v), d0, h0)
            rec["primary_by_variant"][v] = _metrics(tr, dl, n_trials)
            for a in selection_value(_sub(test, d0, h0), tr, _tc(cfg, v)):
                rec["attribution"].append({"strategy": f"pre-registered {v}", **a})
            if i == 0:
                daily = dl
        tr_s, daily_s = backtest(test, _tc(cfg, best[2]), best[0], best[1])
        ms = _metrics(tr_s, daily_s, n_trials)
        for a in selection_value(_sub(test, best[0], best[1]), tr_s, _tc(cfg, best[2])):
            rec["attribution"].append({"strategy": f"chosen d={best[0]} {best[1]} {best[2]}", **a})
        rec.update({"selected": f"d={best[0]} {best[1]} {best[2]}", "selected_val_sharpe": best_sr})
        rec.update({f"selected_{k}": v for k, v in ms.items()})

        # decay over entry delays at the primary horizon (test), every variant
        rec["decay"] = []
        for v in variants:
            for d in cfg.align.delays_min:
                ic_d = daily_ic(_sub(test, d, h0))
                trd, dld = backtest(test, _tc(cfg, v), d, h0)
                md = _metrics(trd, dld, n_trials)
                rec["decay"].append(
                    {
                        "variant": v,
                        "delay_min": d,
                        "ic": float(ic_d.mean()) if len(ic_d) else float("nan"),
                        "net_bps": md.get("net_bps_per_trade", float("nan")),
                        "gross_bps": md.get("gross_bps_per_trade", float("nan")),
                        "net_sharpe": md["net_sharpe"],
                        "sr_t": md["sr_t"],
                        "n_trades": md.get("n_trades", 0),
                    }
                )

        # increment over the previous rung
        if prev is not None:
            p_name, p_test, p_daily = prev
            a = daily_ic(_sub(test, d0, h0))
            b = daily_ic(_sub(p_test, d0, h0))
            diff = (a - b).dropna()
            rec["vs_prev"] = p_name
            rec["d_ic"] = float(diff.mean()) if len(diff) else float("nan")
            rec["d_ic_t"] = nw_tstat(diff)
            X = pd.DataFrame({"prev": p_daily})
            if factors is not None:
                X = X.join(factors, how="left")
            sp = ols_nw(daily, X)
            rec["span_alpha_ann"] = sp["alpha"] * 252
            rec["span_alpha_t"] = sp["alpha_t"]
            rec["span_r2"] = sp["r2"]
        prev = (name, test, daily)
        rows.append(rec)

    any_preds = next(iter(preds_by.values()))
    out = {
        "drift": {
            split: drift_by_delay(any_preds[any_preds["split"] == split], h0)
            for split in ("validation", "test")
        },
        "name": cfg.name,
        "primary": {"delay_min": d0, "horizon": h0},
        "variants": variants,
        "n_trials": n_trials,
        "test_start": cfg.eval.test_start,
        "blocks": rows,
    }
    return out, preds_by


# ---------------------------------------------------------------- report
def _f(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return str(x)


def write_ladder(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation.json").write_text(json.dumps(res, indent=2, default=str))
    p = res["primary"]
    L = [
        f"# Benchmark ladder: {res['name']}",
        "",
        f"Test period starts {res['test_start']}. Pre-registered strategy: entry {p['delay_min']} min "
        f"after the news, exit {p['horizon']}. Trials counted for the deflated Sharpe: {res['n_trials']}.",
        "",
        "Returns per trade: *at bid/ask* fills buys at the ask and sells at the bid (spreads paid) "
        "and adds the hedge; *net* also subtracts impact, borrow and the hedge's costs; "
        "*est. cost* is the ex-ante cost the trade rule compared the forecast with. "
        "Net Sharpe is annualised; (t) = Sharpe x sqrt(years). Shorts are skipped while the "
        "Rule 201 short-sale circuit breaker is on (`trading.rule201`).",
        "",
        "## Pre-registered strategy (test, after costs)",
        "",
        "| block | variant | val IC | test IC (NW t) | net Sharpe (t) | deflated SR | net bps/trade | at bid/ask bps/trade | est. cost bps | trades | hit rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for b in res["blocks"]:
        for v, m in b["primary_by_variant"].items():
            L.append(
                f"| {b['block']} | {v} | {_f(b['val_ic'], 4)} | {_f(b['test_ic'], 4)} ({_f(b['test_ic_t'], 2)}) | "
                f"{_f(m.get('net_sharpe'), 2)} ({_f(m.get('sr_t'), 2)}) | {_f(m.get('deflated_sharpe'), 2)} | "
                f"{_f(m.get('net_bps_per_trade'), 1)} | {_f(m.get('gross_bps_per_trade'), 1)} | "
                f"{_f(m.get('est_cost_bps_per_trade'), 1)} | {m.get('n_trades', 0)} | "
                f"{_f(m.get('hit_rate'), 3)} |"
            )
    L += ["", "## Increment over the previous rung (test)", "",
          "| block | vs | Δ IC (NW t) | spanning alpha, ann. (NW t) | R² |", "|---|---|---|---|---|"]  # fmt: skip
    for b in res["blocks"]:
        if "vs_prev" in b:
            L.append(
                f"| {b['block']} | {b['vs_prev']} | {_f(b['d_ic'], 4)} ({_f(b['d_ic_t'], 2)}) | "
                f"{_f(b['span_alpha_ann'], 4)} ({_f(b['span_alpha_t'], 2)}) | {_f(b['span_r2'], 3)} |"
            )
    L += ["", "## Strategy chosen on validation, scored on test", "",
          "| block | chosen | val net Sharpe | test net Sharpe (t) | deflated SR | net bps/trade | trades |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for b in res["blocks"]:
        L.append(
            f"| {b['block']} | {b['selected']} | {_f(b['selected_val_sharpe'], 2)} | "
            f"{_f(b.get('selected_net_sharpe'), 2)} ({_f(b.get('selected_sr_t'), 2)}) | "
            f"{_f(b.get('selected_deflated_sharpe'), 2)} | {_f(b.get('selected_net_bps_per_trade'), 1)} | "
            f"{b.get('selected_n_trades', 0)} |"
        )
    L += ["", f"## Decay over entry delay (test, exit {p['horizon']})", "",
          "| block | variant | delay (min) | IC | at bid/ask bps | net bps | net Sharpe (t) | trades |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for b in res["blocks"]:
        for r in b["decay"]:
            L.append(
                f"| {b['block']} | {r['variant']} | {r['delay_min']} | {_f(r['ic'], 4)} | {_f(r['gross_bps'], 1)} | "
                f"{_f(r['net_bps'], 1)} | {_f(r['net_sharpe'], 2)} ({_f(r['sr_t'], 2)}) | {r['n_trades']} |"
            )
    L += ["", "## Is it the model or the drift? (test)", "",
          "Per trade, after all costs, at one fixed size. *drift* = taking that side on every row "
          "where it is allowed; *picked* = the rows the model chose; *selection* = picked - drift "
          "(what the model added; NW t over days); *sizing* = what the position sizes added. "
          "A strategy whose profit is mostly drift has no model edge.", "",
          "| block | strategy | side | allowed | picked | drift bps (t) | picked bps | selection bps (t) | sizing bps |",
          "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for b in res["blocks"]:
        for a in b.get("attribution", []):
            L.append(
                f"| {b['block']} | {a['strategy']} | {a['side']} | {a['n_allowed']} | {a['n_picked']} | "
                f"{_f(a['drift_bps'], 1)} ({_f(a['drift_t'], 2)}) | {_f(a['picked_bps'], 1)} | "
                f"{_f(a['selection_bps'], 1)} ({_f(a['selection_t'], 2)}) | {_f(a['sizing_bps'], 1)} |"
            )
    for split, rows in res.get("drift", {}).items():
        years = sorted({k for r in rows for k in r if k[:1] == "y" and k[1:].isdigit()})
        L += ["", f"## Raw drift after entry ({split}, exit {p['horizon']}, mid to mid, no costs)", "",
              "Stock minus benchmark, every event, long side. Negative = the average stock fell. "
              "*after up / down* = events whose price had risen / fallen between the news and the entry.", "",
              "| delay (min) | events | mean bps (NW t) | share negative | after up | after down | "
              + " | ".join(y[1:] for y in years) + " |",
              "|---" * (6 + len(years)) + "|"]  # fmt: skip
        for r in rows:
            L.append(
                f"| {r['delay_min']} | {r['n']} | {_f(r['mean_bps'], 1)} ({_f(r['t'], 2)}) | "
                f"{_f(r['share_negative'], 3)} | {_f(r.get('after_up_bps'), 1)} | "
                f"{_f(r.get('after_down_bps'), 1)} | "
                + " | ".join(_f(r.get(y), 1) for y in years)
                + " |"
            )
    (out_dir / "ablation.md").write_text("\n".join(L) + "\n")

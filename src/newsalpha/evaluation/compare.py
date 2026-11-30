"""Compare several ladders (e.g. entry at the news vs. entry at the open) side by side.

Running two designs and keeping the better one is itself a choice, so the rule is fixed:

    1. every design's ladder is run with the SAME trial count: the sum over all designs,
       so the deflated Sharpe of each pays for the whole search;
    2. the winner is the (design, block) whose validation-chosen strategy has the best
       net Sharpe ON VALIDATION;
    3. its test result is the one number to quote. Test columns of the other rows are
       shown for information; picking by them would be selection on the test set.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from newsalpha.config import RunConfig


def ladder_trials(cfg: RunConfig) -> int:
    """Strategies one ladder searches: (delay, horizon) x variants x blocks."""
    tradable = [d for d in cfg.align.delays_min if d >= cfg.eval.min_tradable_delay_min]
    combos = len(tradable or cfg.align.delays_min) * len(cfg.align.horizons)
    variants = len(cfg.eval.select_variants or [cfg.trading.variant])
    return combos * variants * max(1, len(cfg.model.blocks))


def summarize(results: list[dict]) -> dict:
    rows = []
    for res in results:
        for b in res["blocks"]:
            rows.append(
                {
                    "design": res["name"],
                    "block": b["block"],
                    "chosen": b["selected"],
                    "val_net_sharpe": b["selected_val_sharpe"],
                    "test_net_sharpe": b.get("selected_net_sharpe", float("nan")),
                    "test_sr_t": b.get("selected_sr_t", float("nan")),
                    "test_deflated_sharpe": b.get("selected_deflated_sharpe", float("nan")),
                    "test_net_bps_per_trade": b.get("selected_net_bps_per_trade", float("nan")),
                    "test_trades": b.get("selected_n_trades", 0),
                    "vs_prev": b.get("vs_prev"),
                    "d_ic": b.get("d_ic", float("nan")),
                    "d_ic_t": b.get("d_ic_t", float("nan")),
                    "span_alpha_ann": b.get("span_alpha_ann", float("nan")),
                    "span_alpha_t": b.get("span_alpha_t", float("nan")),
                }
            )
    ok = [r for r in rows if math.isfinite(r["val_net_sharpe"])]
    winner = max(ok, key=lambda r: r["val_net_sharpe"]) if ok else None
    return {
        "designs": [r["name"] for r in results],
        "n_trials": results[0]["n_trials"] if results else 0,
        "winner": winner,
        "rows": rows,
    }


def _f(x, nd=2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:,.{nd}f}" if isinstance(x, float) else str(x)


def write_comparison(summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(summary, indent=2, default=str))
    w = summary["winner"]
    L = [
        "# Design comparison: " + " vs ".join(summary["designs"]),
        "",
        f"Trials counted for every deflated Sharpe: {summary['n_trials']} (all designs together).",
        "",
    ]
    if w:
        L += [
            f"**Chosen on validation:** {w['design']} / {w['block']} ({w['chosen']}), "
            f"validation net Sharpe {_f(w['val_net_sharpe'])}.",
            "",
            f"**Its test result (the number to quote):** net Sharpe {_f(w['test_net_sharpe'])} "
            f"(t {_f(w['test_sr_t'])}), deflated Sharpe {_f(w['test_deflated_sharpe'])}, "
            f"{_f(w['test_net_bps_per_trade'], 1)} bps per trade after costs, {w['test_trades']} trades.",
            "",
        ]
    else:
        L += ["No design produced a tradable strategy on validation.", ""]
    L += [
        "## All designs and rungs",
        "",
        "Chosen by the validation column only. Test columns are for information.",
        "",
        "| design | block | strategy chosen on validation | val net Sharpe | test net Sharpe (t) | deflated SR | net bps/trade | trades |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summary["rows"]:
        mark = (
            " **(chosen)**" if w and r["design"] == w["design"] and r["block"] == w["block"] else ""
        )
        L.append(
            f"| {r['design']} | {r['block']}{mark} | {r['chosen']} | {_f(r['val_net_sharpe'])} | "
            f"{_f(r['test_net_sharpe'])} ({_f(r['test_sr_t'])}) | {_f(r['test_deflated_sharpe'])} | "
            f"{_f(r['test_net_bps_per_trade'], 1)} | {r['test_trades']} |"
        )
    L += [
        "",
        "## What each rung adds over the one before it (test, pre-registered strategy)",
        "",
        "| design | block | vs | Δ IC (NW t) | spanning alpha, ann. (NW t) |",
        "|---|---|---|---|---|",
    ]
    for r in summary["rows"]:
        if r["vs_prev"]:
            L.append(
                f"| {r['design']} | {r['block']} | {r['vs_prev']} | {_f(r['d_ic'], 4)} ({_f(r['d_ic_t'])}) | "
                f"{_f(r['span_alpha_ann'], 4)} ({_f(r['span_alpha_t'])}) |"
            )
    (out_dir / "comparison.md").write_text("\n".join(L) + "\n")

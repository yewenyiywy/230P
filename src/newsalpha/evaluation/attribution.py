"""Where does a strategy's profit come from: the model's choices, or a drift anyone could take?

A short-only strategy can look good because the model picks the right stocks to short, or
because every stock in the sample fell after the news and the model merely shorted. The two
are separated by pricing the naive strategy on the same rows with the same fills and costs:

    drift     mean net return of taking that side on EVERY row where it is allowed
    picked    mean net return of the rows the model chose, at the same fixed size
    selection picked - drift, with a Newey-West t over days       <- what the model added
    sizing    notional-weighted minus equal-weighted return of the model's actual trades
                                                                  <- what position sizes added

All returns are per trade, after spread, impact, borrow and hedge, at a fixed small notional
so that the comparison is like for like. `drift_by_delay` reports the raw mid-to-mid target
(stock minus benchmark, no costs) for every entry delay, split by year and by the sign of
the market's reaction before entry (a first move that is partly taken back shows up as a
negative mean after up-moves and a positive one after down-moves).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from newsalpha.config import TradingConfig, is_hedged
from newsalpha.trading.backtest import realise
from newsalpha.trading.rules import decide

SIDES = {"short": -1, "long": 1}


def always(sub: pd.DataFrame, cfg: TradingConfig, side: int, notional: float = 10_000.0):
    """Net return of taking `side` on every row of `sub` where the rules allow it."""
    hedged = is_hedged(cfg.variant)
    variant = ("short_only_hedged" if side < 0 else "long_only_hedged") if hedged else "long_only"
    if side < 0 and not hedged:
        return pd.Series(dtype=float)
    naive = cfg.model_copy(update={"variant": variant, "kappa": 0.0, "min_prob_profit": None})
    d = decide(sub.assign(pred=float(side)), naive)
    d = d[d["side"] == side].assign(notional=notional, trade=True)
    return realise(d, naive)["net_ret"] if len(d) else pd.Series(dtype=float)


def _nw_t(x: pd.Series, lags: int = 5) -> float:
    from newsalpha.evaluation.ablation import nw_tstat

    return nw_tstat(x, lags)


def selection_value(sub: pd.DataFrame, trades: pd.DataFrame, cfg: TradingConfig) -> list[dict]:
    """One row per side the strategy traded: drift, picked, selection (t), sizing."""
    rows = []
    for name, side in SIDES.items():
        mine = trades[trades["side"] == side] if len(trades) else trades
        if not len(mine):
            continue
        everyone = always(sub, cfg, side)
        if everyone.empty:
            continue
        picked = everyone.reindex(mine.index).dropna()
        day = sub["session_date"]
        by_day = pd.DataFrame(
            {"all": everyone.groupby(day.reindex(everyone.index)).mean(),
             "picked": picked.groupby(day.reindex(picked.index)).mean()}
        ).dropna()  # fmt: skip
        w = mine["notional"] / mine["notional"].sum()
        rows.append(
            {
                "side": name,
                "n_allowed": int(len(everyone)),
                "n_picked": int(len(picked)),
                "drift_bps": 1e4 * everyone.mean(),
                "drift_t": _nw_t(everyone.groupby(day.reindex(everyone.index)).mean()),
                "picked_bps": 1e4 * picked.mean(),
                "selection_bps": 1e4 * (picked.mean() - everyone.mean()),
                "selection_t": _nw_t(by_day["picked"] - by_day["all"]),
                "sizing_bps": 1e4 * ((w * mine["net_ret"]).sum() - mine["net_ret"].mean()),
            }
        )
    return rows


def drift_by_delay(preds: pd.DataFrame, horizon: str) -> list[dict]:
    """Mean mid-to-mid target (stock minus benchmark, no costs) per entry delay and year."""
    sub = preds[preds["horizon"] == horizon]
    rows = []
    for d, g in sub.groupby("delay_min"):
        daily = g.groupby("session_date")["target"].mean()
        row = {"delay_min": int(d), "n": int(len(g)), "mean_bps": 1e4 * g["target"].mean(),
               "t": _nw_t(daily), "share_negative": float((g["target"] < 0).mean())}  # fmt: skip
        if "ar_react" in g:  # does the first reaction reverse? mean target after an up / down move
            row["after_up_bps"] = 1e4 * g.loc[g["ar_react"] > 0, "target"].mean()
            row["after_down_bps"] = 1e4 * g.loc[g["ar_react"] < 0, "target"].mean()
        years = pd.to_datetime(g["session_date"]).dt.year
        row |= {f"y{y}": 1e4 * v for y, v in g.groupby(years)["target"].mean().items()}
        rows.append(row)
    return rows


def capacity_row(trades: pd.DataFrame, cap: pd.Series | None = None) -> dict:
    """Sizes behind a capacity line: a Sharpe that moves with capital is a change of weights."""
    if not len(trades):
        return {"mean_notional": float("nan"), "weighted_net_bps": float("nan"), "share_at_cap": float("nan")}  # fmt: skip
    w = trades["notional"] / trades["notional"].sum()
    out = {
        "mean_notional": float(trades["notional"].mean()),
        "weighted_net_bps": float(1e4 * (w * trades["net_ret"]).sum()),
    }
    if cap is not None:
        out["share_at_cap"] = float(
            np.isclose(trades["notional"], cap.reindex(trades.index)).mean()
        )
    return out

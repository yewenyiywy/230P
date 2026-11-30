"""Trade decision (plan, Trading layer -> Trade rule).

    side  = sign(forecast), restricted by the variant and the no-short rules
            (price floor, Rule 201 short-sale circuit breaker)
    edge  = side * forecast - estimated cost
    trade = edge > kappa * sigma_hat
            or, with trading.min_prob_profit = p, the calibrated filter: the edge must
            survive the error band learned from past out-of-sample forecasts

Sizing depends on cost (impact grows with size) and cost on sizing, so we
size first at the cap, cost that size, then let `sizing` shrink it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from newsalpha.config import TradingConfig
from newsalpha.trading.costs import total_cost
from newsalpha.trading.sizing import size_positions


def decide(preds: pd.DataFrame, cfg: TradingConfig) -> pd.DataFrame:
    df = preds.copy()
    side = pd.Series(np.sign(df["pred"]), index=df.index)
    if cfg.variant in ("long_only", "long_only_hedged"):
        side = side.clip(lower=0)
    elif cfg.variant == "short_only_hedged":
        side = side.clip(upper=0)
    side = side.where(~((side < 0) & (df["price"] < cfg.no_short_below_price)), 0)
    if cfg.rule201 and "ssr" in df:  # short-sale circuit breaker: cannot sell the bid
        side = side.where(~((side < 0) & (df["ssr"] > 0)), 0)
    df["side"] = side
    df["notional"] = size_positions(df, cfg, edge=None)
    df["cost_est"] = total_cost(df, side, df["notional"], cfg)
    df["edge"] = side * df["pred"] - df["cost_est"]
    if cfg.min_prob_profit is not None and "err_lo" in df:
        # calibrated filter: the forecast still clears its cost after the error that a share
        # `min_prob_profit` of comparable past forecasts stayed within (models.calibrate)
        band = np.where(side > 0, df["err_lo"], -df["err_hi"])
        df["edge_lb"] = df["edge"] + band
        df["trade"] = (side != 0) & (df["edge_lb"] > 0)  # NaN band (no track record) = no trade
    else:
        df["trade"] = (side != 0) & (df["edge"] > cfg.kappa * df["sigma_hat"].fillna(np.inf))
    df["notional"] = np.where(df["trade"], size_positions(df, cfg, edge=df["edge"]), 0.0)
    return df

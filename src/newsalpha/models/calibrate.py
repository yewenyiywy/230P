"""Calibrated trade filter: how wrong has the model been, out of sample, so far?

A point forecast says nothing about its own reliability, and the spread of the TARGET
(`sigma_hat`) is far wider than any real forecast, so `edge > kappa * sigma_hat` is a
blunt filter. This module gives every prediction an error band learned from the
model's own track record (split-conformal style, updated walk-forward):

    error      e = target - pred, scaled by the stock's daily volatility
    past set   earlier out-of-sample predictions of the same (delay, horizon) whose
               exit came before this row's fold started: errors that were KNOWN by then
    err_lo     the (1 - p) quantile of past errors, in return units for this row
    err_hi     the p quantile

`trading.rules.decide` then trades a long only if pred - cost + err_lo > 0, i.e. if at
least a share p of comparable past forecasts would still have earned their cost, and a
short only if -pred - cost - err_hi > 0. Rows with fewer than `min_obs` past errors get
no band and are not traded: no track record, no trade.

The guarantee is the conformal one (coverage under exchangeability), which regime
shifts weaken; `coverage_table` reports what was actually realised.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _scale(df: pd.DataFrame) -> pd.Series:
    s = df["sigma_daily"]
    return s.fillna(s.median()).fillna(0.02).clip(lower=1e-4)


def _ns(ts: pd.Series) -> np.ndarray:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(None).to_numpy().astype("datetime64[ns]")


def add_error_bands(preds: pd.DataFrame, p: float, min_obs: int = 200) -> pd.DataFrame:
    """Add err_lo / err_hi (return units) from past out-of-sample errors only."""
    if not 0.5 <= p < 1:
        raise ValueError("min_prob_profit must be in [0.5, 1)")
    out = preds.copy()
    scale = _scale(out)
    z = ((out["target"] - out["pred"]) / scale).to_numpy()
    exit_ts = _ns(out["exit_ts"])
    fold_ts = _ns(out["fold_start"])
    lo = np.full(len(out), np.nan)
    hi = np.full(len(out), np.nan)
    for _, idx in out.groupby(["delay_min", "horizon"]).indices.items():
        g_exit, g_z, g_fold = exit_ts[idx], z[idx], fold_ts[idx]
        order = np.argsort(g_exit)
        sorted_exit, sorted_z = g_exit[order], g_z[order]
        for fold in np.unique(g_fold):
            n_past = np.searchsorted(sorted_exit, fold, side="left")  # exited before the fold
            past = sorted_z[:n_past]
            past = past[np.isfinite(past)]
            if len(past) < min_obs:
                continue
            rows = idx[g_fold == fold]
            lo[rows] = np.quantile(past, 1 - p)
            hi[rows] = np.quantile(past, p)
    out["err_lo"] = lo * scale.to_numpy()
    out["err_hi"] = hi * scale.to_numpy()
    return out


def coverage_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Realised share of targets above pred + err_lo and below pred + err_hi, by split.
    Both should be close to p if the bands are honest."""
    d = preds.dropna(subset=["err_lo", "err_hi"])
    if d.empty:
        return pd.DataFrame(columns=["split", "n", "above_lo", "below_hi"])
    e = d["target"] - d["pred"]
    return (
        pd.DataFrame(
            {"split": d["split"], "above_lo": e > d["err_lo"], "below_hi": e < d["err_hi"]}
        )
        .groupby("split")
        .agg(n=("above_lo", "size"), above_lo=("above_lo", "mean"), below_hi=("below_hi", "mean"))
        .reset_index()
    )

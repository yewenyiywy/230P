"""List the (symbol, time) pairs at which the call portfolio needs a quote: quote_requests.csv.

    python scripts/build_quote_requests.py <handoff folder> [out.csv]

For every call with a position (top or bottom fifth of the tone-change signal, 2020 onwards) it
writes three rows: the end of the entry minute under the loose clock, the end of the entry minute
under the strict clock, and 15:59 New York time on the exit day. scripts/pull_alpaca_quotes.py then
asks Alpaca for the first quote at or after each time; its output, saved as
<handoff folder>/data/alpaca_quotes.csv, is read by report/build_report.py (add_costs).

The request file and the quotes are built from licensed data and are not in the repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
import build_report as br  # noqa: E402


def main() -> None:
    handoff = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("quote_requests.csv")
    df = pd.read_parquet(handoff / "data" / "event_panel.parquet")
    for k in br.GROUPS.values():
        df["z_" + k] = br.trailing_z(df, k)
    df["sig"] = df[["z_" + k for k in br.GROUPS.values()]].mean(axis=1, skipna=False)
    pos = br.trailing_positions(df, "sig")
    d = df[(pos != 0) & (df["call_date"] >= br.VAL) & df["day1"].notna()]
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    exit_time = pd.to_datetime(d["day1"]).dt.tz_localize("America/New_York") + pd.Timedelta(
        hours=15, minutes=59
    )
    times = [
        (pd.to_datetime(d["ts_A"], utc=True) + pd.Timedelta(seconds=59)).dt.strftime(fmt),
        (pd.to_datetime(d["ts_Af"], utc=True) + pd.Timedelta(seconds=59)).dt.strftime(fmt),
        exit_time.dt.tz_convert("UTC").dt.strftime(fmt),
    ]
    rows = pd.concat([pd.DataFrame({"symbol": d["symbol"], "at_utc": t}) for t in times])
    rows = rows.dropna().drop_duplicates().sort_values(["at_utc", "symbol"])
    rows.to_csv(out, index=False)
    print(f"{len(rows)} requests for {len(d)} positions -> {out}")


if __name__ == "__main__":
    main()

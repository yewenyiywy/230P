"""One lazily opened WRDS connection (credentials from ~/.pgpass, user from WRDS_USERNAME)."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd


def connect() -> Any:
    import wrds  # optional dependency: pip install -e ".[wrds]"

    user = os.environ.get("WRDS_USERNAME")
    return wrds.Connection(**({"wrds_username": user} if user else {}))


def sql(db: Any, query: str) -> pd.DataFrame:
    """raw_sql with plain numpy dtypes (WRDS returns numpy_nullable by default)."""
    df = db.raw_sql(query)
    for c in df.columns:
        dt = str(df[c].dtype)
        if dt in ("Int64", "Int32", "Float64", "Float32"):
            df[c] = df[c].astype("float64")
        elif dt in ("string", "string[python]", "string[pyarrow]"):
            df[c] = df[c].astype(object)
    return df


def sql_list(values) -> str:
    """Render a Python iterable as a SQL IN-list."""
    out = []
    for v in values:
        out.append(f"'{v}'" if isinstance(v, str) else str(int(v)))
    return "(" + ",".join(out) + ")"

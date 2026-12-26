"""Read the input table: one row per trade, any unit."""
import numpy as np
import pandas as pd

COLS = ["gross", "cost"]


def load_returns(source):
    """CSV path or DataFrame -> clean table. Bad input raises; nothing is repaired."""
    df = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    if missing := {"date", *COLS} - set(df):
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("the table has no rows")
    out = df[COLS].astype(float).assign(date=pd.to_datetime(df["date"]).dt.normalize())
    if out["date"].isna().any() or not np.isfinite(out[COLS].to_numpy()).all():
        raise ValueError("missing or infinite values")
    out = out.assign(net=out["gross"] - out["cost"])
    tol = 1e-6 * out[COLS].abs().to_numpy().max()
    if "net" in df and not np.allclose(df["net"].astype(float), out["net"], rtol=0, atol=tol):
        raise ValueError("net does not equal gross - cost")
    return out.sort_values("date", kind="stable", ignore_index=True)


def daily(table, how="mean"):
    """One row per day, because trades on the same day are not independent."""
    if how not in ("mean", "sum"):
        raise ValueError("how must be 'mean' or 'sum'")
    return table.groupby("date")[["gross", "cost", "net"]].agg(how)

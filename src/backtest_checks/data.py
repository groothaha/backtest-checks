"""Read and validate the input table: one row per trade."""
import numpy as np
import pandas as pd


def load_returns(source):
    """Return a clean table with columns date, gross, cost, net.

    `source` is a CSV path or a DataFrame. `cost` is what was paid, so it is
    normally positive; a rebate is negative. `net` is optional and must equal
    gross - cost when present. Any unit works (fraction, bp, dollars) as long as
    all three columns share it. Bad input raises instead of being repaired.
    """
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    missing = {"date", "gross", "cost"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("the table has no rows")
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]).dt.normalize(),
        "gross": pd.to_numeric(df["gross"]).astype(float),
        "cost": pd.to_numeric(df["cost"]).astype(float),
    })
    if out["date"].isna().any() or not np.isfinite(out[["gross", "cost"]].to_numpy()).all():
        raise ValueError("date, gross and cost must not contain missing or infinite values")
    out = out.assign(net=out["gross"] - out["cost"])
    if "net" in df.columns:
        given = pd.to_numeric(df["net"]).astype(float).to_numpy()
        scale = max(out["gross"].abs().max(), out["cost"].abs().max(), 1e-300)
        if not np.allclose(given, out["net"], rtol=0, atol=1e-6 * scale):
            raise ValueError("net does not equal gross - cost")
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def daily(table, how="mean"):
    """Combine trades of the same day, because they are not independent.

    how="mean" is an equal-weight basket; how="sum" is total profit per day.
    Days without a trade are not added: include them as zero rows if they matter.
    """
    if how not in ("mean", "sum"):
        raise ValueError("how must be 'mean' or 'sum'")
    return getattr(table.groupby("date")[["gross", "cost", "net"]], how)()

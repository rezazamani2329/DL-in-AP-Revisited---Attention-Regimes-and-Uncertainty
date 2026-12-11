"""Compare our characteristics with CPZ's released values, stock by stock.
Reports the average monthly cross-sectional Spearman correlation and coverage."""
import sys
import numpy as np, pandas as pd
from wrds_conn import RAW


def validate(path, cols, start=19670101, end=20161231):
    p = pd.read_parquet(f"{RAW}/cpz_panel.parquet", columns=["date", "permno"] + cols)
    p = p[p.date.between(start, end)]
    p["ym"] = pd.to_datetime(p.date.astype(str)).dt.to_period("M")
    o = pd.read_parquet(path, columns=["permno", "ym"] + cols)
    y = p.merge(o, on=["permno", "ym"], how="left", suffixes=("_cpz", ""))
    rows = []
    for c in cols:
        cov = y[c].notna().mean()
        z = y[[ "ym", c + "_cpz", c]].dropna()
        z["r1"] = z.groupby("ym")[c + "_cpz"].rank(); z["r2"] = z.groupby("ym")[c].rank()
        rho = z.groupby("ym")[["r1", "r2"]].corr().xs("r1", level=1)["r2"]
        rows.append((c, round(cov, 3), round(rho.mean(), 3), round(rho.quantile(0.05), 3)))
    print(pd.DataFrame(rows, columns=["char", "coverage", "mean_rank_corr", "p5_month"]).to_string(index=False))


if __name__ == "__main__":
    validate(sys.argv[1], sys.argv[2].split(","))

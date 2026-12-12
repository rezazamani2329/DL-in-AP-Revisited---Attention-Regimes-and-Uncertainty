"""Assemble the stock panel in Chen-Pelger-Zhu's format.
Universe: stocks with a return in month t and all 46 characteristics available.
Each characteristic is rank-normalized within the month to [-0.5, 0.5] with
ordinal ranks, ties broken by PERMNO (this reproduces CPZ's released values).
Output: Char_<name>.npz with date (YYYYMMDD), variable (ret + 46), data (T, N, 47),
missing entries = -99.99, and a long-format parquet with raw values."""
import glob, sys
import numpy as np, pandas as pd
from wrds_conn import RAW

CPZ = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets/char"
OUT = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new"
VARS = [str(v) for v in np.load(f"{CPZ}/Char_test.npz")["variable"]]
CHARS = VARS[1:]


def panel():
    m = pd.read_parquet(f"{RAW}/chars_monthly.parquet")
    a = pd.read_parquet(f"{RAW}/chars_annual.parquet")
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{RAW}/chars_daily/daily_*.parquet"))], ignore_index=True)[["permno", "ym", "Beta", "IdioVol", "Resid_Var", "Variance", "Spread", "SUV"]]
    p = m.merge(a, on=["permno", "ym"], how="left").merge(d, on=["permno", "ym"], how="left")
    p = p.replace([np.inf, -np.inf], np.nan)
    p = p[p.exret.notna()]
    p["complete"] = p[CHARS].notna().all(axis=1)
    return p


def rank_normalize(p):
    q = p[p.complete].sort_values(["ym", "permno"]).copy()
    g = q.groupby("ym")
    n = g.permno.transform("size")
    for c in CHARS:
        r = g[c].rank(method="first")          # ties broken by PERMNO order
        q[c] = (r - 1) / (n - 1) - 0.5
    return q


def to_npz(q, start, end, name):
    q = q[(q.ym >= pd.Period(start, "M")) & (q.ym <= pd.Period(end, "M"))]
    months = sorted(q.ym.unique()); stocks = sorted(q.permno.unique())
    ti = {m: i for i, m in enumerate(months)}; si = {s: i for i, s in enumerate(stocks)}
    data = np.full((len(months), len(stocks), len(VARS)), -99.99)
    data[q.ym.map(ti).values, q.permno.map(si).values, :] = q[["exret"] + CHARS].values
    dates = np.array([int(m.to_timestamp(how="end").strftime("%Y%m%d")) for m in months])
    np.savez_compressed(f"{OUT}/Char_{name}.npz", date=dates, variable=np.array(VARS), data=data,
                        permno=np.array(stocks))
    print(name, data.shape, "stocks/month:", int((data[:, :, 0] != -99.99).sum(1).mean()))


if __name__ == "__main__":
    p = panel()
    p.to_parquet(f"{OUT}/panel_raw.parquet")
    q = rank_normalize(p)
    q.to_parquet(f"{OUT}/panel_ranked.parquet")
    cnt = q.groupby("ym").size()
    print("stocks per month, 1967-2016:", int(cnt[(cnt.index >= pd.Period("1967-01", "M")) & (cnt.index <= pd.Period("2016-12", "M"))].mean()),
          "| 2017-2025:", int(cnt[cnt.index >= pd.Period("2017-01", "M")].mean()))
    to_npz(q, "1967-01", "1986-12", "train")
    to_npz(q, "1987-01", "1991-12", "valid")
    to_npz(q, "1992-01", "2016-12", "test")
    to_npz(q, "2017-01", "2025-12", "new_2017_2025")

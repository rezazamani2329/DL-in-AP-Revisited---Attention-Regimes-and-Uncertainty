"""Raw (untransformed) monthly macro series: FRED-MD (current vintage), cross-sectional
medians of the 46 raw characteristics, and 8 Welch-Goyal predictors. Then, for each CPZ
macro variable, find the transformation (FRED-MD tCodes 1-7) and lag that best reproduce
CPZ's released values over 1967-2016."""
import numpy as np, pandas as pd
from wrds_conn import RAW
NEW = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new"
CPZ = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets/macro"


def raw_series():
    f = pd.read_csv(f"{RAW}/fredmd/2026-11-MD.csv").iloc[1:]
    f = f[f.sasdate.notna()]
    f.index = pd.to_datetime(f.sasdate, format="%m/%d/%Y").dt.to_period("M")
    f = f.drop(columns="sasdate").astype(float)
    tc = pd.read_csv(f"{RAW}/fredmd/2026-11-MD.csv", nrows=1).iloc[0, 1:].astype(float)
    g = pd.read_csv(f"{RAW}/fredmd/goyal_monthly_2025.csv", thousands=",")
    g.index = pd.PeriodIndex(g.yyyymm.astype(str), freq="M")
    w = pd.DataFrame({"dp": np.log(g.D12) - np.log(g.Index), "ep": np.log(g.E12) - np.log(g.Index),
                      "b/m": g["b/m"], "ntis": g.ntis, "tbl": g.tbl, "tms": g.lty - g.tbl,
                      "dfy": g.BAA - g.AAA, "svar": g.svar})
    p = pd.read_parquet(f"{NEW}/panel_raw.parquet")
    p = p[p.complete]
    chars = [c for c in p.columns if c not in ("permno", "ym", "ret", "exret", "complete")]
    med = p.groupby("ym")[chars].median()
    return f.join(w, how="outer").join(med, how="outer"), tc


def transform(x, k):
    x = x.astype(float); lx = np.log(x.where(x > 0))
    return {1: x, 2: x.diff(), 3: x.diff().diff(), 4: lx, 5: lx.diff(), 6: lx.diff().diff(),
            7: (x / x.shift(1) - 1).diff()}[k]


if __name__ == "__main__":
    R, tc = raw_series()
    R.to_parquet(f"{NEW}/macro_raw.parquet")
    z = [np.load(f"{CPZ}/macro_{s}.npz", allow_pickle=True) for s in ("train", "valid", "test")]
    var = [str(v) for v in z[0]["variable"]]
    dates = pd.PeriodIndex(pd.to_datetime(np.concatenate([q["date"] for q in z]), format="%m/%d/%y").map(lambda d: d.replace(year=d.year - 100) if d.year > 2030 else d), freq="M")
    C = pd.DataFrame(np.concatenate([q["data"] for q in z]), index=dates, columns=var)
    rows = []
    for v in var:
        if v not in R:
            rows.append((v, None, None, np.nan, np.nan)); continue
        best = (None, None, -2, np.nan)
        for k in range(1, 8):
            for lag in (0, 1, -1):
                y = transform(R[v], k).shift(lag).reindex(C.index)
                ok = y.notna() & C[v].notna()
                if ok.sum() < 100 or y[ok].std() == 0: continue
                r = np.corrcoef(y[ok], C[v][ok])[0, 1]
                if r > best[2]:
                    best = (k, lag, r, (C[v][ok] / y[ok]).median())
        rows.append((v, *best))
    out = pd.DataFrame(rows, columns=["var", "tcode", "lag", "corr", "scale"])
    out["fred_tcode"] = out["var"].map(tc)
    out.to_csv(f"{NEW}/macro_transform_map.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
    print(out.round(3).to_string())

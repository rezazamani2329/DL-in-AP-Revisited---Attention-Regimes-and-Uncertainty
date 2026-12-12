"""Build CPZ's 178 macro series for 1967-2025 and save them in CPZ's format.
  - 124 FRED-MD series (current vintage), FRED-MD transformation codes, one-month lag
    (row t holds month t-1 data, as in CPZ).
  - 46 cross-sectional medians of the raw characteristics (all stocks with the
    characteristic), with the transformation that best matches CPZ over 1967-2016.
  - 8 Welch-Goyal predictors with the transformation that best matches CPZ.
Four FRED-MD series were discontinued and are replaced by their closest successor:
  AMBSL -> BOGMBASE, MZMSL -> M2SL, VXOCLSx -> VIXCLSx, 'S&P: indust' -> 'S&P 500'."""
import numpy as np, pandas as pd
from macro_infer import raw_series, transform
NEW = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new"
CPZ = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets/macro"
SUB = {"AMBSL": "BOGMBASE", "MZMSL": "M2SL", "VXOCLSx": "VIXCLSx", "S&P: indust": "S&P 500"}


def cpz_frame():
    z = [np.load(f"{CPZ}/macro_{s}.npz", allow_pickle=True) for s in ("train", "valid", "test")]
    var = [str(v) for v in z[0]["variable"]]
    d = pd.to_datetime(np.concatenate([q["date"] for q in z]), format="%m/%d/%y")
    d = d.map(lambda x: x.replace(year=x.year - 100) if x.year > 2030 else x)
    return pd.DataFrame(np.concatenate([q["data"] for q in z]), index=pd.PeriodIndex(d, freq="M"), columns=var), var


def best_fit(x, c):
    best = (-2, 1, 0)
    for k in range(1, 8):
        for lag in (0, 1):
            y = transform(x, k).shift(lag).reindex(c.index); ok = y.notna() & c.notna()
            if ok.sum() < 100 or y[ok].std() == 0: continue
            r = np.corrcoef(y[ok], c[ok])[0, 1]
            if r > best[0]: best = (r, k, lag)
    return best


if __name__ == "__main__":
    R, tc = raw_series()
    p = pd.read_parquet(f"{NEW}/panel_raw.parquet")
    C, var = cpz_frame()
    med = p.groupby("ym")[var[124:170]].median()          # all stocks with the characteristic
    R = R.drop(columns=var[124:170], errors="ignore").join(med, how="outer")
    idx = pd.period_range("1967-01", "2025-12", freq="M")
    out, rep = pd.DataFrame(index=idx), []
    for i, v in enumerate(var):
        src = SUB.get(v, v)
        if i < 124:                                      # FRED-MD: official code, lag 1
            k, lag = int(tc[src]), 1
            y = transform(R[src], k).shift(lag)
            ok = y.reindex(C.index).notna() & C[v].notna()
            r = np.corrcoef(y.reindex(C.index)[ok], C[v][ok])[0, 1] if ok.sum() > 24 else np.nan
        else:
            r, k, lag = best_fit(R[src], C[v])
            y = transform(R[src], k).shift(lag)
        out[v] = y.reindex(idx)
        rep.append((v, src, k, lag, round(r, 3)))
    rep = pd.DataFrame(rep, columns=["var", "source", "tcode", "lag", "corr_with_cpz_1967_2016"])
    rep.to_csv(f"{NEW}/macro_build_report.csv", index=False)
    out.to_parquet(f"{NEW}/macro_all.parquet")
    print(rep.groupby(pd.cut(rep.index, [-1, 123, 169, 177], labels=["FRED-MD", "char medians", "Welch-Goyal"]))
          .corr_with_cpz_1967_2016.describe().round(3))
    print(rep[rep.corr_with_cpz_1967_2016 < 0.9].to_string())
    miss = out.loc["2017-01":].isna().sum(); print("missing in 2017-2025:", miss[miss > 0].to_dict())
    o = out.loc["2017-01":"2025-12"].ffill()
    dates = np.array([f"{m.month}/1/{m.year % 100:02d}" for m in o.index])
    np.savez_compressed(f"{NEW}/macro_new_2017_2025.npz", date=dates, variable=np.array(var), data=o.values)
    print("saved", o.shape)

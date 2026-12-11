"""Recover CRSP PERMNOs for the stocks in Chen-Pelger-Zhu's data by matching
their excess return in each month to CRSP (ret - rf) of the same month.
Output: one row per (date, cpz column) with the matched permno (or NaN)."""
import numpy as np, pandas as pd
from wrds_conn import RAW

CPZ = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets/char"
m = pd.read_parquet(f"{RAW}/crsp_msf_legacy.parquet", columns=["permno", "date", "ret"])
ff = pd.read_parquet(f"{RAW}/ff_factors_monthly.parquet", columns=["date", "rf"])
m["ym"] = pd.to_datetime(m.date).dt.to_period("M")
ff["ym"] = pd.to_datetime(ff.date).dt.to_period("M")
m = m.merge(ff[["ym", "rf"]], on="ym", how="left").dropna(subset=["ret"])
m["key"] = np.round((m.ret.astype(float) - m.rf.astype(float)) * 1e6).astype(np.int64)
groups = {k: g for k, g in m.groupby("ym")}

out = []
rfs = []
for split in ["train", "valid", "test"]:
    z = np.load(f"{CPZ}/Char_{split}.npz")
    d, dates = z["data"], z["date"]
    for t, dt in enumerate(dates):
        ym = pd.Period(str(dt)[:6], "M")
        r = d[t, :, 0]
        cols = np.where(r != -99.99)[0]
        rc = r[cols]
        g = groups[ym]
        gret = np.sort(g.ret.astype(float).values)
        # infer the risk-free rate CPZ subtracted this month: mode of (crsp ret - cpz ret)
        # over the nearest CRSP return for each CPZ return
        idx = np.clip(np.searchsorted(gret, rc + float(g.rf.iloc[0])), 1, len(gret) - 1)
        near = np.where(np.abs(gret[idx] - rc - g.rf.iloc[0]) < np.abs(gret[idx - 1] - rc - g.rf.iloc[0]), gret[idx], gret[idx - 1])
        rf_hat = pd.Series(np.round(near - rc, 6)).mode().iloc[0]
        # exact match on excess returns rounded to 6 decimals, allowing +-1 in the last digit
        key = np.round(rc * 1e6).astype(np.int64)
        gkey = np.round((g.ret.astype(float).values - rf_hat) * 1e6).astype(np.int64)
        gk = pd.Series(g.permno.values, index=gkey)
        cnt = gk.index.value_counts()
        uniq = gk[gk.index.map(cnt) == 1]
        perm = pd.Series(key).map(uniq).to_numpy(dtype=float, copy=True)
        for off in (1, -1):
            miss = np.isnan(perm)
            if miss.any():
                perm[miss] = pd.Series(key[miss] + off).map(uniq).values
        rfs.append((dt, rf_hat, float(g.rf.iloc[0])))
        out.append(pd.DataFrame({"split": split, "t": t, "date": dt, "col": cols, "permno": perm}))
res = pd.concat(out, ignore_index=True)
res.to_parquet(f"{RAW}/cpz_permno_map.parquet")
pd.DataFrame(rfs, columns=["date", "rf_cpz", "rf_ff"]).to_csv(f"{RAW}/cpz_rf_inferred.csv", index=False)
s = res.groupby("split").permno.apply(lambda x: x.notna().mean())
print("match rate by split:\n", s.round(4))
print("months:", res.date.nunique(), "rows:", len(res), "unique permnos:", res.permno.nunique())
dup = res.dropna().duplicated(["date", "permno"]).sum(); print("duplicate permno within month:", dup)

# CPZ columns are persistent stocks within each split: assign each column the
# permno that wins the month-by-month vote, then verify the full return series.
vote = (res.dropna().groupby(["split", "col"]).permno
        .agg(lambda s: s.value_counts().index[0]).rename("permno_col").reset_index())
res = res.drop(columns="permno").merge(vote, on=["split", "col"], how="left")
m["date_i"] = m.ym.dt.strftime("%Y%m").astype(int)
chk = res.dropna().copy(); chk["date_i"] = (chk.date // 100).astype(int)
chk = chk.merge(m[["permno", "date_i", "ret", "rf"]], left_on=["permno_col", "date_i"], right_on=["permno", "date_i"], how="left")
cpz_ret = {}
for split in ["train", "valid", "test"]:
    z = np.load(f"{CPZ}/Char_{split}.npz"); cpz_ret[split] = z["data"][:, :, 0]
chk["cpz"] = [cpz_ret[s][t, c] for s, t, c in zip(chk.split, chk.t, chk.col)]
chk["ok"] = np.abs(chk.ret.astype(float) - chk.rf.astype(float) - chk.cpz) < 1.5e-6
print("column-level coverage:", res.permno_col.notna().mean().round(4),
      "| months verified:", chk.ok.mean().round(4))
res = res.rename(columns={"permno_col": "permno"})
res.to_parquet(f"{RAW}/cpz_permno_map.parquet")
print("unique permnos:", res.permno.nunique(),
      "| duplicate permno within month:", res.dropna().duplicated(["date", "permno"]).sum())

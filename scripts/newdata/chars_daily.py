"""Characteristics from CRSP daily data, following Chen-Pelger-Zhu Table A.VII.
All are measured with data up to the end of month t-1 and stored on row t.
  Variance   variance of daily returns over months t-2..t-1
  Resid_Var  variance of FF3 residuals of daily excess returns over months t-2..t-1
  IdioVol    its square root (the two-month window matches CPZ best)
  Spread     average daily (high - low) / midpoint in month t-1
  Beta       Frazzini-Pedersen: corr of overlapping 3-day log excess returns (5 years,
             >= 750 obs) times ratio of 1-year daily log-return volatilities (>= 120 obs)
  SUV        standardized unexplained volume in month t-1 (see suv())
Rel2High is built in chars_monthly.py from split-adjusted month-end prices.
Variants of the less precisely documented ones are kept as extra columns so that
validation against CPZ can pick the definition that matches."""
import glob, os, sys
import numpy as np, pandas as pd
from wrds_conn import RAW

DD = f"{RAW}/crsp_daily"


def load_years(y0, y1):
    fs = [f"{DD}/dsf_{y}.parquet" for y in range(y0, y1 + 1) if os.path.exists(f"{DD}/dsf_{y}.parquet")]
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d["date"] = pd.to_datetime(d.date)
    for c in ["ret", "prc", "vol", "shrout", "bidlo", "askhi", "bid", "ask"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    ff = pd.read_parquet(f"{RAW}/ff_factors_daily.parquet"); ff["date"] = pd.to_datetime(ff.date)
    for c in ["mktrf", "smb", "hml", "rf"]:
        ff[c] = ff[c].astype(float)
    d = d.merge(ff, on="date", how="left")
    d["ym"] = d.date.dt.to_period("M")
    return d.sort_values(["permno", "date"])


def ols_resid_var(S, n, k):
    """S: array (G, k+1, k+1) of cross-product sums of [1, x..., y]; returns SSR/(n-k)."""
    Sxx = S[:, :k, :k]; Sxy = S[:, :k, k]; Syy = S[:, k, k]
    ok = n > k + 1
    b = np.full(Sxy.shape, np.nan)
    try:
        b[ok] = np.linalg.solve(Sxx[ok], Sxy[ok][..., None])[..., 0]
    except np.linalg.LinAlgError:
        for i in np.where(ok)[0]:
            try:
                b[i] = np.linalg.solve(Sxx[i], Sxy[i])
            except np.linalg.LinAlgError:
                pass
    ssr = Syy - np.einsum("gk,gk->g", b, Sxy)
    return np.where(ok, ssr / np.maximum(n - k, 1), np.nan)


def month_sums(d, cols):
    """per (permno, ym): cross-product sums of the design [1, cols...]"""
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    k = X.shape[1]
    prods = {}
    key = d[["permno", "ym"]]
    P = pd.DataFrame({f"p{i}_{j}": X[:, i] * X[:, j] for i in range(k) for j in range(i, k)})
    P["permno"] = d.permno.values; P["ym"] = d.ym.values
    return P.groupby(["permno", "ym"]).sum(), k


def to_mats(Ssum, k):
    G = len(Ssum); S = np.zeros((G, k, k))
    for i in range(k):
        for j in range(i, k):
            S[:, i, j] = S[:, j, i] = Ssum[f"p{i}_{j}"].values
    return S


def window_sum(df, months):
    """sum of the current and previous (months-1) calendar months per permno"""
    out = df.copy()
    idx = df.index
    for lag in range(1, months):
        sh = df.copy()
        sh.index = pd.MultiIndex.from_arrays([idx.get_level_values(0), idx.get_level_values(1) + lag])
        out = out.add(sh.reindex(idx), fill_value=0)
    return out


def regression_chars(d):
    x = d.dropna(subset=["ret", "mktrf", "smb", "hml", "rf"]).copy()
    x["exr"] = x.ret - x.rf
    S1, k = month_sums(x, ["mktrf", "smb", "hml", "exr"])
    S2 = window_sum(S1, 2)
    n1 = S1["p0_0"].values; n2 = S2["p0_0"].values
    res = pd.DataFrame(index=S1.index)
    res["IdioVol_1m"] = np.sqrt(np.clip(ols_resid_var(to_mats(S1, k), n1, 4), 0, None))
    res["Resid_Var"] = ols_resid_var(to_mats(S2, k), n2, 4)
    res["IdioVol"] = np.sqrt(np.clip(res.Resid_Var, 0, None))
    # Variance of raw daily returns over two months
    V1, kv = month_sums(x, ["ret"])
    V2 = window_sum(V1, 2)
    n = V2.p0_0.values
    res["Variance"] = np.where(n > 1, (V2.p1_1.values - V2.p0_1.values ** 2 / n) / np.maximum(n - 1, 1), np.nan)
    V1n = V1.p0_0.values
    res["Variance_1m"] = np.where(V1n > 1, (V1.p1_1.values - V1.p0_1.values ** 2 / V1n) / np.maximum(V1n - 1, 1), np.nan)
    return res


def spread_chars(d):
    x = d.copy()
    q = (x.ask > 0) & (x.bid > 0) & (x.ask >= x.bid)
    x["sp_quote"] = np.where(q, (x.ask - x.bid) / ((x.ask + x.bid) / 2), np.nan)
    h = (x.askhi > 0) & (x.bidlo > 0) & (x.askhi >= x.bidlo)
    x["sp_hl"] = np.where(h, (x.askhi - x.bidlo) / ((x.askhi + x.bidlo) / 2), np.nan)
    x["sp_comb"] = x.sp_quote.fillna(x.sp_hl)
    # on days without trades CRSP reports bid/ask in bidlo/askhi and a negative price
    x["sp_notrade"] = np.where(x.prc < 0, x.sp_hl, np.nan)
    x["sp_comb2"] = x.sp_quote.fillna(x.sp_notrade)
    g = x.groupby(["permno", "ym"])
    return pd.DataFrame({"Spread": g.sp_hl.mean(), "Spread_quote": g.sp_quote.mean()})


def rel2high(d):
    x = d[["permno", "date", "ym", "prc", "askhi"]].copy()
    x["p"] = x.prc.abs()
    x["hi"] = x.askhi.where(x.askhi > 0).fillna(x.p)
    out = []
    for p, g in x.groupby("permno", sort=False):
        g = g.set_index("date")
        mx_p = g.p.rolling("365D", min_periods=1).max()
        mx_h = g.hi.rolling("365D", min_periods=1).max()
        last = g.assign(mx_p=mx_p, mx_h=mx_h).groupby("ym").tail(1)
        out.append(pd.DataFrame({"permno": p, "ym": last.ym.values,
                                 "Rel2High": (last.p / last.mx_p).values,
                                 "Rel2High_hi": (last.p / last.mx_h).values}))
    return pd.concat(out).set_index(["permno", "ym"])


def beta_fp(d):
    x = d.dropna(subset=["ret", "mktrf", "rf"])[["permno", "date", "ym", "ret", "mktrf", "rf"]].copy()
    x["li"] = np.log1p(x.ret) - np.log1p(x.rf)
    x["lm"] = np.log1p(x.mktrf + x.rf) - np.log1p(x.rf)
    out = []
    for p, g in x.groupby("permno", sort=False):
        g = g.set_index("date")
        sd_i = g.li.rolling("365D", min_periods=120).std()
        sd_m = g.lm.rolling("365D", min_periods=120).std()
        r3i = g.li.rolling(3, min_periods=3).sum(); r3m = g.lm.rolling(3, min_periods=3).sum()
        c = r3i.rolling("1826D", min_periods=750).corr(r3m)
        b = c * sd_i / sd_m
        last = pd.DataFrame({"ym": g.ym, "b": b}).groupby("ym").tail(1)
        out.append(pd.DataFrame({"permno": p, "ym": last.ym.values, "Beta": last.b.values}))
    return pd.concat(out).set_index(["permno", "ym"])


def suv(d):
    """Standardized unexplained volume (Garfinkel 2009). Daily volume is regressed on
    [1, |r|+, |r|-] over months t-3..t-2; the fitted model predicts volume on the days
    of month t-1, and SUV is the average residual divided by the regression's residual
    standard deviation (matches CPZ ranks at 0.999)."""
    x = d.dropna(subset=["ret", "vol"])[["permno", "date", "ym", "ret", "vol"]].copy()
    x["rp"] = x.ret.clip(lower=0); x["rn"] = (-x.ret).clip(lower=0)
    S1, k = month_sums(x, ["rp", "rn", "vol"])
    S2 = window_sum(S1, 2)
    n = S2.p0_0.values; M = to_mats(S2, k)
    b = np.full((len(n), 3), np.nan)
    for i in np.where(n > 5)[0]:
        try:
            b[i] = np.linalg.solve(M[i, :3, :3], M[i, :3, 3])
        except np.linalg.LinAlgError:
            pass
    s2 = (M[:, 3, 3] - np.einsum("gk,gk->g", b, M[:, :3, 3])) / np.maximum(n - 3, 1)
    B = pd.DataFrame(np.column_stack([b, np.sqrt(np.clip(s2, 0, None))]), index=S2.index, columns=["b0", "b1", "b2", "s"])
    B.index = pd.MultiIndex.from_arrays([B.index.get_level_values(0), B.index.get_level_values(1) + 1])
    y = x.merge(B.reset_index(), on=["permno", "ym"], how="left")
    y["u"] = (y.vol - (y.b0 + y.b1 * y.rp + y.b2 * y.rn)) / y.s.where(y.s > 0)
    return pd.DataFrame({"SUV": y.groupby(["permno", "ym"]).u.mean()})


def build(year):
    d = load_years(year - 5, year)
    res = regression_chars(d).join(spread_chars(d), how="outer")
    res = res.join(beta_fp(d), how="outer").join(suv(d), how="outer")
    res = res.reset_index()
    # values measured in month t-1 belong to row t
    res["ym"] = res.ym + 1
    res = res[res.ym.dt.year == year]
    return res


if __name__ == "__main__":
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    out = f"{RAW}/chars_daily"; os.makedirs(out, exist_ok=True)
    for y in range(y0, y1 + 1):
        f = f"{out}/daily_{y}.parquet"
        if os.path.exists(f) and "--force" not in sys.argv:
            continue
        r = build(y)
        r.to_parquet(f)
        print(y, r.shape, flush=True)

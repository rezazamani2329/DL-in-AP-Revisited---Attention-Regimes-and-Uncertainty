"""Characteristics from CRSP monthly data, following Chen-Pelger-Zhu Table A.VII.
Timing (verified against CPZ's released data): the row dated month t holds the
return of month t and characteristics known at the end of month t-1.
  ST_REV  return of t-1          r2_1    return of t-2
  r12_2   t-12..t-2              r12_7   t-12..t-7
  r36_13  t-36..t-13             LT_Rev  t-60..t-13
  LME     market cap at t-1      LTurnover volume/shares at t-1
  MktBeta 60-month (min 24) regression slope on the market, ending t-1
  Rel2High split-adjusted price at t-1 / its maximum month-end value over t-12..t-1
  D2P     dividends per share July(y-1)..June(y) / market cap June(y), updated each July
"""
import numpy as np, pandas as pd
from wrds_conn import RAW

LEG = f"{RAW}/crsp_msf_legacy.parquet"; V2 = f"{RAW}/crsp_msf_v2.parquet"


def load_monthly():
    a = pd.read_parquet(LEG, columns=["permno", "date", "ret", "retx", "prc", "shrout", "vol"])
    b = pd.read_parquet(V2, columns=["permno", "date", "ret", "retx", "prc", "shrout", "vol"])
    b = b[pd.to_datetime(b.date) > pd.Timestamp("2024-12-31")]
    m = pd.concat([a, b], ignore_index=True)
    m["ym"] = pd.to_datetime(m.date).dt.to_period("M")
    for c in ["ret", "retx", "prc", "shrout", "vol"]:
        m[c] = m[c].astype(float)
    m["me"] = m.prc.abs() * m.shrout
    return m.sort_values(["permno", "ym"]).drop_duplicates(["permno", "ym"])


def cumret(g, a, b):
    """compounded return over months t-a .. t-b for each row (window of a-b+1 months)."""
    lr = np.log1p(g)
    s = lr.shift(b).rolling(a - b + 1, min_periods=a - b + 1).sum()
    return np.expm1(s)


def build():
    m = load_monthly()
    ff = pd.read_parquet(f"{RAW}/ff_factors_monthly.parquet", columns=["date", "mktrf", "rf"])
    ff["ym"] = pd.to_datetime(ff.date).dt.to_period("M"); ff = ff.drop(columns="date")
    m = m.merge(ff, on="ym", how="left")
    # make a balanced monthly grid per permno so that shifts are calendar months
    out = []
    for p, g in m.groupby("permno", sort=False):
        idx = pd.period_range(g.ym.min(), g.ym.max(), freq="M")
        g = g.set_index("ym").reindex(idx)
        r = g.ret
        o = pd.DataFrame(index=idx)
        o["permno"] = p
        o["ret"] = r
        o["exret"] = r - g.rf
        o["ST_REV"] = r.shift(1)
        o["r2_1"] = r.shift(2)
        o["r12_2"] = cumret(r, 12, 2)
        o["r12_7"] = cumret(r, 12, 7)
        o["r36_13"] = cumret(r, 36, 13)
        o["LT_Rev"] = cumret(r, 60, 13)
        o["LME"] = g.me.shift(1)
        o["LTurnover"] = (g.vol / g.shrout).shift(1)
        # 60-month rolling beta on the market excess return, ending t-1
        y = (r - g.rf).shift(1); x = g.mktrf.shift(1)
        ok = y.notna() & x.notna()
        yy, xx = y.where(ok), x.where(ok)
        n = ok.astype(float).rolling(60, min_periods=1).sum()
        mx = xx.rolling(60, min_periods=24).mean(); my = yy.rolling(60, min_periods=24).mean()
        cxy = (xx * yy).rolling(60, min_periods=24).mean() - mx * my
        vx = (xx * xx).rolling(60, min_periods=24).mean() - mx * mx
        o["MktBeta"] = (cxy / vx).where(n >= 24)
        # dividends per share: (ret - retx) * lagged price, summed July(y-1)..June(y).
        # CPZ divide the per-share amount (CRSP DIVAMT) by total market cap in June(y);
        # this quirk is reproduced because it matches their released ranks (corr 0.99).
        div = (g.ret - g.retx) * g.prc.abs().shift(1)
        o["_div12"] = div.rolling(12, min_periods=1).sum()
        o["_me"] = g.me
        out.append(o)
    c = pd.concat(out).rename_axis("ym").reset_index()
    # D2P: value computed at end of June y, used for rows July y .. June y+1
    june = c[c.ym.dt.month == 6][["permno", "ym", "_div12", "_me"]].copy()
    june["D2P"] = june._div12 / june._me
    june["year"] = june.ym.dt.year
    c["year"] = np.where(c.ym.dt.month >= 7, c.ym.dt.year, c.ym.dt.year - 1)
    c = c.merge(june[["permno", "year", "D2P"]], on=["permno", "year"], how="left")
    c = c.drop(columns=["_div12", "_me", "year"])
    c = c[c.ret.notna()]
    # Rel2High: split-adjusted month-end price at t-1 over its maximum in t-12..t-1.
    # Computed from the CIZ (v2) file for all years so the adjustment factor is consistent.
    v = pd.read_parquet(V2, columns=["permno", "date", "prc", "cfacpr"])
    v["ym"] = pd.to_datetime(v.date).dt.to_period("M")
    v["pa"] = v.prc.astype(float).abs() / v.cfacpr.astype(float).where(v.cfacpr.astype(float) > 0)
    v = v.sort_values(["permno", "ym"]).drop_duplicates(["permno", "ym"])
    rh = []
    for p, g in v.groupby("permno", sort=False):
        idx = pd.period_range(g.ym.min(), g.ym.max(), freq="M")
        pa = g.set_index("ym").pa.reindex(idx)
        rh.append(pd.DataFrame({"permno": p, "ym": idx + 1, "Rel2High": (pa / pa.rolling(12, min_periods=1).max()).values}))
    c = c.merge(pd.concat(rh), on=["permno", "ym"], how="left")
    c.to_parquet(f"{RAW}/chars_monthly.parquet")
    print(c.shape, c.ym.min(), c.ym.max())


if __name__ == "__main__":
    build()

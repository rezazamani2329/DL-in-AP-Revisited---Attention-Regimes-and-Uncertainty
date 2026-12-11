"""Accounting characteristics from Compustat, following Chen-Pelger-Zhu Table A.VII.
Fama-French timing by Compustat fiscal year: fiscal year y-1 (FYEAR) is used for rows
July(y) .. June(y+1). Market equity for price ratios is December(y-1)."""
import numpy as np, pandas as pd
from wrds_conn import RAW


def safe_div(a, b):
    b = b.where(b != 0)
    return a / b


def accounting(consecutive=True):
    f = pd.read_parquet(f"{RAW}/comp_funda.parquet")
    f["datadate"] = pd.to_datetime(f.datadate)
    num = [c for c in f.columns if c not in ("gvkey", "datadate", "fyear", "fyr")]
    f[num] = f[num].astype(float)
    f = f.sort_values(["gvkey", "datadate"]).drop_duplicates(["gvkey", "datadate"], keep="last")
    # preferred stock and book equity
    ps = f.pstkrv.fillna(f.pstkl).fillna(f.pstk)
    sh = f.seq.fillna(f.ceq + ps).fillna(f["at"] - f["lt"])
    f["be"] = sh + f.txditc.fillna(0) - ps.fillna(0)
    f["be"] = f.be.where(f.be > 0)
    f["owc"] = f.act - f.che - f.lct - f.dlc.fillna(0) - f.txp.fillna(0)
    f["adjsh"] = f.csho * f.ajex
    f["noa_lvl"] = (f["at"] - f.che - f.ivao.fillna(0)) - (f["at"] - f.dlc.fillna(0) - f.dltt.fillna(0) - f.mib.fillna(0) - f.pstk.fillna(0) - f.ceq)
    g = f.groupby("gvkey")
    # previous fiscal year (require consecutive years)
    lagged = ["at", "be", "owc", "adjsh", "noa_lvl", "ppegt", "invt"]
    prev = g[lagged + ["fyear"]].shift(1)
    consec = ((f.fyear - prev.fyear) == 1) if consecutive else prev.fyear.notna()
    for c in lagged:
        f["l_" + c] = prev[c].where(consec)
    c = pd.DataFrame({"gvkey": f.gvkey, "datadate": f.datadate, "fyear": f.fyear})
    c["AT"] = f["at"]
    c["AC"] = safe_div(safe_div(f.owc, f.adjsh) - safe_div(f.l_owc, f.l_adjsh), safe_div(f.be, f.adjsh))
    c["ATO"] = safe_div(f.sale, f.l_noa_lvl)
    c["C"] = safe_div(f.che, f["at"])
    c["CF"] = safe_div(f.ni + f.dp - f.wcapch.fillna(0) - f.capx, f.be)
    c["CTO"] = safe_div(f.sale, f["l_at"])
    c["D2A"] = safe_div(f.dp, f["at"])
    c["DPI2A"] = safe_div((f.ppegt - f.l_ppegt) + (f.invt - f.l_invt), f["l_at"])
    c["FC2Y"] = safe_div(f.xsga + f.xrd.fillna(0) + f.xad.fillna(0), f.sale)
    c["Investment"] = safe_div(f["at"], f["l_at"]) - 1
    c["Lev"] = safe_div(f.dltt + f.dlc, f.dltt + f.dlc + f.seq)
    c["NI"] = np.log(f.adjsh.where(f.adjsh > 0)) - np.log(f.l_adjsh.where(f.l_adjsh > 0))
    c["NOA"] = safe_div(f.noa_lvl, f["l_at"])
    c["OA"] = safe_div((f.owc - f.l_owc) - f.dp, f["l_at"])
    c["OL"] = safe_div(f.cogs + f.xsga, f["at"])
    c["OP"] = safe_div(f.revt - f.cogs - f.xint.fillna(0) - f.xsga, f.be)
    c["PCM"] = safe_div(f.sale - f.cogs, f.sale)
    c["PM"] = safe_div(f.oiadp, f.sale)
    c["PROF"] = safe_div(f.gp, f.be)
    c["RNA"] = safe_div(f.oiadp, f.l_noa_lvl)
    c["ROA"] = safe_div(f.ib, f["l_at"])
    c["ROE"] = safe_div(f.ib, f.l_be)
    c["SGA2S"] = safe_div(f.xsga, f.sale)
    # pieces divided by market equity later
    c["_be"] = f.be; c["_ib"] = f.ib; c["_cf"] = f.ib + f.dp + f.txdb.fillna(0)
    c["_sale"] = f.sale; c["_at"] = f["at"]
    # Tobin's Q uses Compustat market value (PRCC_F * CSHO); matches CPZ ranks exactly
    c["Q"] = safe_div(f["at"] + f.prcc_f * f.csho - f.ceq - f.txdb.fillna(0), f["at"])
    return c


def build(timing="fyear", consecutive=True, out_name="chars_annual"):
    c = accounting(consecutive)
    link = pd.read_parquet(f"{RAW}/ccm_link.parquet")
    link["linkdt"] = pd.to_datetime(link.linkdt)
    link["linkenddt"] = pd.to_datetime(link.linkenddt).fillna(pd.Timestamp("2099-12-31"))
    c = c.merge(link, on="gvkey")
    c = c[(c.datadate >= c.linkdt) & (c.datadate <= c.linkenddt)]
    c["year"] = (c.datadate.dt.year + 1) if timing == "datadate" else (c.fyear.astype(float) + 1)  # used from July of the next calendar year
    c = c.sort_values(["permno", "year", "datadate"]).drop_duplicates(["permno", "year"], keep="last")
    m = pd.read_parquet(f"{RAW}/chars_monthly.parquet", columns=["permno", "ym", "LME"])
    msf = pd.read_parquet(f"{RAW}/crsp_msf_legacy.parquet", columns=["permno", "date", "prc", "shrout"])
    v2 = pd.read_parquet(f"{RAW}/crsp_msf_v2.parquet", columns=["permno", "date", "prc", "shrout"])
    msf = pd.concat([msf, v2[pd.to_datetime(v2.date) > pd.Timestamp("2024-12-31")]])
    msf["ym"] = pd.to_datetime(msf.date).dt.to_period("M")
    msf["me"] = msf.prc.astype(float).abs() * msf.shrout.astype(float)
    dec = msf[msf.ym.dt.month == 12][["permno", "ym", "me"]].copy()
    dec["year"] = dec.ym.dt.year + 1
    c = c.merge(dec[["permno", "year", "me"]].rename(columns={"me": "me_dec"}), on=["permno", "year"], how="left")
    c["A2ME"] = safe_div(c._at, c.me_dec)
    c["BEME"] = safe_div(c._be, c.me_dec)
    c["CF2P"] = safe_div(c._cf, c.me_dec)
    c["E2P"] = safe_div(c._ib, c.me_dec)
    c["S2P"] = safe_div(c._sale, c.me_dec)
    # expand to monthly rows July(year) .. June(year+1)
    m["year"] = np.where(m.ym.dt.month >= 7, m.ym.dt.year, m.ym.dt.year - 1)
    keep = [k for k in c.columns if not k.startswith("_") and k not in ("gvkey", "linktype", "linkprim", "linkdt", "linkenddt", "me_dec", "datadate", "fyear")]
    out = m.merge(c[keep], on=["permno", "year"], how="left")
    out = out.drop(columns=["year", "LME"])
    out.to_parquet(f"{RAW}/{out_name}.parquet")
    print(out.shape)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        build(sys.argv[1], sys.argv[2] == "1", sys.argv[3])
    else:
        build()

"""Interpret the four ARIMA macro states: which macroeconomic groups each principal
component loads on (training-period loadings), and variance explained.
Output: results/arima_macro_state/tables/factor_interpretation.csv, factor_top_loadings.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))
from arima_state import pca_factors  # noqa: E402

GROUPS = {
    "Output and income": "rpi w875rx1 indpro ipfpnss ipfinal ipcongd ipdcongd ipncongd ipbuseq ipmat ipdmat ipnmat ipmansics ipb51222s ipfuels cumfns",
    "Labor market": "hwi hwiuratio clf16ov ce16ov unrate uempmean uemplt5 uemp5to14 uemp15ov uemp15t26 uemp27ov claimsx payems usgood ces1021000001 uscons manemp dmanemp ndmanemp srvprd ustpu uswtrade ustrade usfire usgovt ces0600000007 awotman awhman",
    "Housing": "houst houstne houstmw housts houstw permit permitne permitmw permits permitw",
    "Consumption, orders, inventories": "dpcera3m086sbea cmrmtsplx retailx amdmnox amdmuox businvx isratiox",
    "Money and credit": "m1sl m2sl m2real ambsl totresns nonborres busloans realln nonrevsl conspi mzmsl dtcolnvhfnm dtcthfnm invest",
    "Interest rates and spreads": "fedfunds cp3mx tb3ms tb6ms gs1 gs5 gs10 aaa baa compapffx tb3smffm tb6smffm t1yffm t5yffm t10yffm aaaffm baaffm",
    "Exchange rates": "exszusx exjpusx exusukx excausx",
    "Prices and wages": "wpsfd49207 wpsfd49502 wpsid61 wpsid62 oilpricex ppicmm cpiaucsl cpiappsl cpitrnsl cpimedsl cusr0000sac cusr0000sad cusr0000sas cpiulfsl cusr0000sa0l2 cusr0000sa0l5 pcepi ddurrg3m086sbea dndgrg3m086sbea dserrg3m086sbea ces0600000008 ces2000000008 ces3000000008",
    "Stock market": "s&p_500 s&p:_indust s&p_div_yield s&p_pe_ratio vxoclsx",
    "Welch-Goyal predictors": "dp ep b/m ntis tbl tms dfy svar",
}


def main():
    m = pd.read_parquet(ROOT / "results/macro/macro_lstm_input.parquet")
    cols = [c for c in m.columns if c != "date"]
    X = m[cols].to_numpy(dtype=np.float64)
    group_of = {v: g for g, vs in GROUPS.items() for v in vs.split()}
    for c in cols:
        group_of.setdefault(c, "Aggregate firm characteristics")
    scores, L = pca_factors(X, 4)
    tr = X[:240] - X[:240].mean(0)
    total = (tr ** 2).sum()
    rows, top = [], []
    for k in range(4):
        w = pd.Series(L[:, k] ** 2, index=cols)          # squared loadings sum to 1
        share = w.groupby(pd.Series(group_of)).sum().sort_values(ascending=False)
        ve = ((tr @ L[:, k]) ** 2).sum() / total
        for g, v in share.items():
            rows.append(dict(factor=k + 1, group=g, share=v, variance_explained=ve))
        s = pd.Series(L[:, k], index=cols)
        for v in s.abs().sort_values(ascending=False).index[:8]:
            top.append(dict(factor=k + 1, variable=v, group=group_of[v], loading=s[v]))
    out = ROOT / "results/arima_macro_state/tables"
    pd.DataFrame(rows).to_csv(out / "factor_interpretation.csv", index=False)
    pd.DataFrame(top).to_csv(out / "factor_top_loadings.csv", index=False)
    d = pd.DataFrame(rows)
    print(d.pivot(index="group", columns="factor", values="share").round(2))
    print(d.groupby("factor").variance_explained.first().round(3))
    print(pd.DataFrame(top).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

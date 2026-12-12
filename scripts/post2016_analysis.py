"""Full analysis of the post-publication period 2017-2025 for paper 1.
Uses the ensemble factors of scripts/frozen_oos_2017_2025.py (models never re-estimated).

  1. Pricing: explained variation (EV) and cross-sectional R^2 of individual stocks. The loading
     networks (as in scripts/pricing_metrics.py, five seeds averaged) are trained on 1967-1986 and
     early-stopped on 1987-1991 with CPZ's data, then applied unchanged to 1992-2016 and 2017-2025.
  2. Fama-French five-factor (plus momentum) alphas and exposures, by period.
  3. Regimes: NBER recessions and high/low lagged market volatility (threshold = 1967-1986 median),
     rolling 60-month Sharpe ratios to 2025.
  4. Sharpe ratios with and without 2020-2021; decile-spread pricing errors after 2016.
Outputs: results/post2016_analysis/
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pricing_metrics as pm

OUT = ROOT / "results/post2016_analysis"; OUT.mkdir(parents=True, exist_ok=True)
CPZ = Path("/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets")
NEW = Path("/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new")
EXT = ROOT.parent / "Deep-Learning-in-Asset-Pricing_-Replication-project/data/external"
MODELS = ["ARIMA", "LSTM", "Transformer"]
DATES = pd.date_range("1967-01-01", "2025-12-01", freq="MS")
SPL = {"test": (300, 600), "post": (600, 708), "post_ex_covid": None}
sr = lambda x: np.mean(x) / np.std(x)

F = pd.read_csv(ROOT / "results/frozen_oos_2017_2025/factors/ensemble_factors.csv", parse_dates=["date"]).set_index("date")[MODELS]

# ---------------- 1. pricing
def panel_all():
    p = pm.load_panel(CPZ)
    with np.load(NEW / "Char_new_2017_2025.npz", allow_pickle=True) as a:
        d = a["data"].astype(np.float32)
    mask = d[:, :, 0] != np.float32(-99.99); m, s = np.nonzero(mask)
    return dict(x=np.concatenate([p["x"], d[m, s, 1:]]), r=np.concatenate([p["r"], d[m, s, 0]]),
                month=np.concatenate([p["month"], m + 600]), slot=np.concatenate([p["slot"], s + 100000]), names=p["names"])

def pricing(P):
    rows, drows = [], []
    covid = (P["month"] >= 636) & (P["month"] < 660)
    for name in MODELS:
        f = F[name].to_numpy(); Fi = f[P["month"]].astype(np.float32)
        y = (P["r"] * Fi * 50).astype(np.float32)
        beta = np.mean([pm.fit_beta(P["x"], y, P["month"], seed=k).astype(np.float64) for k in range(5)], axis=0)
        r64 = P["r"].astype(np.float64); m = P["month"]
        lam = np.bincount(m, beta * r64, 708) / np.bincount(m, beta * beta, 708)
        eps = r64 - lam[m] * beta
        for split, (a, b) in {"1992-2016": (300, 600), "2017-2025": (600, 708)}.items():
            ev, xs, xsw = pm.ev_xs(P["r"], eps, m, P["slot"], a, b)
            rows.append(dict(model=name, period=split, EV=ev, XS_R2=xs, XS_R2_weighted=xsw))
        for d in pm.decile_alphas(P, f, P["names"], 600, 708):
            drows.append(dict(model=name, period="2017-2025", **d))
        print(name, rows[-2:], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pricing.csv", index=False)
    pd.DataFrame(drows).to_csv(OUT / "decile_alphas_post.csv", index=False)

# ---------------- 2. factor regressions
ff = pd.read_csv(EXT / "fama_french_5_monthly.csv", parse_dates=["date"]).set_index("date")
mom = pd.read_parquet(NEW / "raw/ff_factors_monthly.parquet"); mom.index = pd.to_datetime(mom.date).dt.to_period("M").dt.to_timestamp()
ff["UMD"] = mom.umd.astype(float)
X = ff.reindex(DATES)[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]]

def ols(y, x):
    Z = np.column_stack([np.ones(len(y)), x]); b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ b; n, k = Z.shape
    # Newey-West (6 lags) standard errors
    S = (Z * e[:, None]).T @ (Z * e[:, None])
    for L in range(1, 7):
        w = 1 - L / 7; G = (Z[L:] * e[L:, None]).T @ (Z[:-L] * e[:-L, None]); S += w * (G + G.T)
    V = np.linalg.inv(Z.T @ Z) @ S @ np.linalg.inv(Z.T @ Z)
    return b, b / np.sqrt(np.diag(V)), 1 - e.var() / y.var()

def factor_regs():
    rows = []
    periods = {"1992-2016": ("1992", "2016"), "2017-2025": ("2017", "2025"), "2017-2019": ("2017", "2019"),
               "2020-2021": ("2020", "2021"), "2022-2025": ("2022", "2025")}
    for name in MODELS:
        y0 = F[name] / F[name].loc["1992":"2016"].std() * F[name].loc["1992":"2016"].std()  # raw returns
        for p, (a, b) in periods.items():
            y = y0.loc[a:b].values; x = X.loc[a:b].values
            bb, tt, r2 = ols(y, x)
            rows.append(dict(model=name, period=p, alpha=bb[0] * 100, alpha_t=tt[0], R2=r2,
                             **{c: bb[i + 1] for i, c in enumerate(X.columns)}, **{c + "_t": tt[i + 1] for i, c in enumerate(X.columns)}))
    pd.DataFrame(rows).to_csv(OUT / "factor_regressions.csv", index=False)
    return pd.DataFrame(rows)

# ---------------- 3. regimes, rolling Sharpe, COVID split
def regimes():
    rec = pd.read_csv(EXT / "usrec_fred.csv"); rec.columns = ["date", "usrec"]; rec["date"] = pd.to_datetime(rec.date)
    rec = rec.set_index("date").usrec.reindex(DATES)
    rec.loc["2017":"2025"] = 0; rec.loc["2020-03":"2020-04"] = 1          # NBER: peak Feb 2020, trough Apr 2020
    mk = X["Mkt-RF"]; lv = mk.rolling(12).std().shift(1)
    thr = lv.loc[:"1986"].median()
    old = pd.read_csv(ROOT / "results/regime_analysis/tables/monthly_regime_labels.csv", parse_dates=["date"]).set_index("date")
    agree = ((lv.reindex(old.index) > thr) == (old.volatility_regime == "High volatility")).mean()
    print("volatility-label agreement with paper, 1992-2016:", round(agree, 3))
    G = F.copy(); G["Market"] = mk
    rows = []
    for p, (a, b) in {"1992-2016": ("1992", "2016"), "2017-2025": ("2017", "2025")}.items():
        g = G.loc[a:b]; hv = (lv.loc[a:b] > thr); rc = rec.loc[a:b] == 1
        for lab, sel in [("All months", slice(None)), ("High volatility", hv.values), ("Low volatility", ~hv.values),
                         ("Recession", rc.values), ("Expansion", ~rc.values)]:
            gg = g[sel] if not isinstance(sel, slice) else g
            rows.append(dict(period=p, regime=lab, months=len(gg), **{m: sr(gg[m]) for m in G}))
        if p == "2017-2025":
            ex = g[(g.index.year < 2020) | (g.index.year > 2021)]
            rows.append(dict(period=p, regime="Excluding 2020-2021", months=len(ex), **{m: sr(ex[m]) for m in G}))
    R = pd.DataFrame(rows); R.to_csv(OUT / "regimes.csv", index=False)
    roll = G.rolling(60).apply(sr, raw=True).loc["1996-12":]; roll.to_csv(OUT / "rolling_sharpe.csv")
    return R, roll

if __name__ == "__main__":
    R, roll = regimes(); print(R.round(2).to_string(index=False))
    FR = factor_regs(); print(FR[["model", "period", "alpha", "alpha_t", "R2", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]].round(2).to_string(index=False))
    if "--no-pricing" not in sys.argv:
        pricing(panel_all())

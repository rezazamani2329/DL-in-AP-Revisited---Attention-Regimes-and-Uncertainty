"""Figure and table for the post-publication test (2017-2025) in paper 1.
Reads results/frozen_oos_2017_2025 (scripts/frozen_oos_2017_2025.py)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/frozen_oos_2017_2025"
FIG, TAB = ROOT / "paper/paper1/figures", ROOT / "paper/paper1/tables"
COLORS = {"ARIMA": "#1b9e77", "LSTM": "#d95f02", "Transformer": "#7570b3", "Market": "#666666"}
F = pd.read_csv(R / "factors/ensemble_factors.csv", parse_dates=["date"]).set_index("date")
ff = pd.read_parquet("/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new/raw/ff_factors_monthly.parquet")
ff.index = pd.to_datetime(ff.date).dt.to_period("M").dt.to_timestamp()
F["Market"] = ff.mktrf.reindex(F.index).astype(float)
f = F.loc["1992":"2025"]

fig, ax = plt.subplots(figsize=(8, 3.6))
for m in ["ARIMA", "LSTM", "Transformer", "Market"]:
    x = f[m] / f[m].loc[:"2016"].std() * 0.15 / np.sqrt(12)
    ax.plot(f.index, np.log1p(x).cumsum(), color=COLORS[m], lw=1.4, ls="--" if m == "Market" else "-", label=m)
ax.axvline(pd.Timestamp("2017-01-01"), color="k", lw=0.8, ls=":")
ax.text(pd.Timestamp("2017-04-01"), ax.get_ylim()[0] + 0.05 * np.diff(ax.get_ylim())[0], "new data", fontsize=8)
ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31"), color="0.9", zorder=0)
ax.set_ylabel("Cumulative log return\n(15% annual volatility)")
ax.legend(frameon=False, ncol=4, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "post2016_cumulative.png", dpi=200); plt.close(fig)

S = pd.read_csv(R / "tables/ensemble_sharpe.csv").set_index("period")
M = pd.read_csv(R / "tables/member_summary.csv")
I = pd.read_csv(R / "tables/post_intervals.csv").set_index("pair")
chk = pd.read_csv(ROOT / "results/frozen_oos_2017_2025_check_stocks/tables/ensemble_sharpe.csv").set_index("period")
labels = {"1992-2016 (test)": "1992--2016 (original test period)", "2017-2025 (new)": "2017--2025 (new data)",
          "2017-2019": "\\quad 2017--2019", "2020-2021": "\\quad 2020--2021 (COVID-19)", "2022-2025": "\\quad 2022--2025"}
L = [r"\begin{table}[H]\centering\small", r"\caption{Post-publication performance, 2017--2025}\label{tab:post}",
     r"\begin{tabular}{lcccc}\toprule", r"& ARIMA & LSTM & Transformer & Market \\\midrule",
     r"\multicolumn{5}{l}{\emph{Panel A: Monthly Sharpe ratio of the nine-seed ensemble}}\\"]
for p, lab in labels.items():
    r = S.loc[p]; L.append(f"{lab} & {r.ARIMA:.2f} & {r.LSTM:.2f} & {r.Transformer:.2f} & {r.Market:.2f} \\\\")
ms = M[M.split == "post"].set_index("model")
L.append("2017--2025, seed mean (s.d.) & " + " & ".join(f"{ms.loc[k,'mean']:.2f} ({ms.loc[k,'std']:.2f})" for k in ["ARIMA", "LSTM", "Transformer"]) + " & \\\\")
c = chk.loc["1992-2016 (test)"]
L.append(f"1992--2016, our rebuilt data & {c.ARIMA:.2f} & {c.LSTM:.2f} & {c.Transformer:.2f} & \\\\\\midrule")
L.append(r"\multicolumn{5}{l}{\emph{Panel B: 2017--2025, 95\% block-bootstrap intervals}}\\")
for k in ["ARIMA", "LSTM", "Transformer"]:
    pass
L.append("Sharpe ratio & " + " & ".join(f"[{I.loc[k+' Sharpe','lo']:.2f}, {I.loc[k+' Sharpe','hi']:.2f}]" for k in ["ARIMA", "LSTM", "Transformer"]) + " & \\\\")
L.append(r"\midrule & ARIMA$-$LSTM & ARIMA$-$Transf. & LSTM$-$Transf. & \\")
L.append("Sharpe difference & " + " & ".join(f"{I.loc[p,'diff']:.2f} [{I.loc[p,'lo']:.2f}, {I.loc[p,'hi']:.2f}]" for p in ["ARIMA - LSTM", "ARIMA - Transformer", "LSTM - Transformer"]) + " & \\\\")
L += [r"\bottomrule\end{tabular}",
      r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{4pt} The models are the nine-seed ensembles estimated on 1967--1991 and used without any re-estimation. "
      r"1992--2016 uses the released data of CPZ; 2017--2025 uses our rebuild of their data from CRSP, Compustat, FRED-MD and \citet{welch2008comprehensive} (Appendix~\ref{app:newdata}). "
      r"The row ``our rebuilt data'' evaluates the same models over 1992--2016 on the rebuilt stock data. Market is the Fama--French market excess return. "
      r"Intervals are basic block-bootstrap intervals with 12-month blocks and 10,000 draws.\end{minipage}", r"\end{table}"]
(TAB / "post2016.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ---------------- side-by-side table: pricing, alphas, regimes (results/post2016_analysis)
A = ROOT / "results/post2016_analysis"
pr = pd.read_csv(A / "pricing.csv").set_index(["model", "period"])
fr = pd.read_csv(A / "factor_regressions.csv").set_index(["model", "period"])
rg = pd.read_csv(A / "regimes.csv").set_index(["period", "regime"])
MOD = ["ARIMA", "LSTM", "Transformer"]
L = [r"\begin{table}[H]\centering\small", r"\setlength{\tabcolsep}{4pt}\caption{The original and the new period side by side}\label{tab:post_side}",
     r"\begin{tabular}{lcccccc}\toprule",
     r"& \multicolumn{3}{c}{1992--2016} & \multicolumn{3}{c}{2017--2025}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"& ARIMA & LSTM & Transf. & ARIMA & LSTM & Transf.\\\midrule",
     r"\multicolumn{7}{l}{\emph{Panel A: Sharpe ratio}}\\"]
def row(label, vals, fmt="{:.2f}"):
    return label + " & " + " & ".join(fmt.format(v) for v in vals) + r" \\"
L.append(row("All months", [S.loc["1992-2016 (test)", m] for m in MOD] + [S.loc["2017-2025 (new)", m] for m in MOD]))
for lab, key in [("High volatility", "High volatility"), ("Low volatility", "Low volatility")]:
    L.append(row(lab, [rg.loc[("1992-2016", key), m] for m in MOD] + [rg.loc[("2017-2025", key), m] for m in MOD]))
L.append("Excluding COVID-19 (2020--21) & & & & " + " & ".join(f"{rg.loc[('2017-2025','Excluding 2020-2021'), m]:.2f}" for m in MOD) + r" \\")
mk = [rg.loc[(p, "All months"), "Market"] for p in ("1992-2016", "2017-2025")]
mx = rg.loc[("2017-2025", "Excluding 2020-2021"), "Market"]
L.append(f"\\quad Market (excl.\\ 2020--21) & \\multicolumn{{3}}{{c}}{{{mk[0]:.2f}}} & \\multicolumn{{3}}{{c}}{{{mk[1]:.2f} ({mx:.2f})}} \\\\\\midrule")
L.append(r"\multicolumn{7}{l}{\emph{Panel B: Alpha on the Fama--French five factors and momentum (\% per month)}}\\")
L.append(row("Alpha", [fr.loc[(m, p), "alpha"] for p in ("1992-2016", "2017-2025") for m in MOD]))
L.append("\\quad $t$-statistic & " + " & ".join(f"({fr.loc[(m, p), 'alpha_t']:.1f})" for p in ("1992-2016", "2017-2025") for m in MOD) + r" \\")
for sub in ("2017-2019", "2020-2021", "2022-2025"):
    L.append(f"\\quad Alpha {sub.replace('-', '--')}{' (COVID-19)' if sub == '2020-2021' else ''} & & & & " + " & ".join(f"{fr.loc[(m, sub), 'alpha']:.2f} ({fr.loc[(m, sub), 'alpha_t']:.1f})" for m in MOD) + r" \\")
L.append(row("Profitability (RMW) loading", [fr.loc[(m, p), "RMW"] for p in ("1992-2016", "2017-2025") for m in MOD]) + r"\midrule")
L.append(r"\multicolumn{7}{l}{\emph{Panel C: Pricing of individual stocks}}\\")
L.append(row("Explained variation (EV)", [pr.loc[(m, p), "EV"] for p in ("1992-2016", "2017-2025") for m in MOD], "{:.3f}"))
L.append(row("Cross-sect.\\ $R^2$ (weighted)", [pr.loc[(m, p), "XS_R2_weighted"] for p in ("1992-2016", "2017-2025") for m in MOD], "{:.3f}"))
L += [r"\bottomrule\end{tabular}",
      r"\begin{minipage}{0.95\linewidth}\footnotesize\vspace{4pt} Nine-seed ensembles estimated on 1967--1991 and never re-estimated. "
      r"Volatility regimes split months by lagged 12-month market volatility at its 1967--1986 median. "
      r"Alphas are intercepts of regressions of the SDF return on the Fama--French five factors and momentum, with Newey--West $t$-statistics (six lags). "
      r"EV and cross-sectional $R^2$ use loading networks trained on 1967--1986 and early-stopped on 1987--1991 (average of five networks), applied unchanged to both periods; "
      r"the 1992--2016 values therefore differ slightly from Table~\ref{tab:pricing}.\end{minipage}", r"\end{table}"]
(TAB / "post2016_side.tex").write_text("\n".join(L) + "\n")

roll = pd.read_csv(A / "rolling_sharpe.csv", parse_dates=["date"]).set_index("date")
fig, ax = plt.subplots(figsize=(8, 3.2))
for m in ["ARIMA", "LSTM", "Transformer", "Market"]:
    ax.plot(roll.index, roll[m], color=COLORS[m], lw=1.3, ls="--" if m == "Market" else "-", label=m)
ax.axhline(0, color="k", lw=0.5); ax.axvline(pd.Timestamp("2017-01-01"), color="k", lw=0.8, ls=":")
ax.set_ylabel("Rolling 60-month\nmonthly Sharpe ratio")
ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "post2016_rolling.png", dpi=200); plt.close(fig)
print("\n".join(L))

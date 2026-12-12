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
          "2017-2019": "\\quad 2017--2019", "2020-2021": "\\quad 2020--2021", "2022-2025": "\\quad 2022--2025"}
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

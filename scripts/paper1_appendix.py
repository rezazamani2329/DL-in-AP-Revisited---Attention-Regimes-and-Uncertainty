"""Appendix tables (LaTeX) and figures for paper 1, generated from the result files.

Run after the analysis scripts (pricing_bootstrap, encoder_comparison_stats,
time_regime_analysis, arima_state_interpretation). Writes
  paper/paper1/tables/app_*.tex
  paper/paper1/figures/app_*.png
so that no appendix number is typed by hand.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(ROOT / "scripts"))
import encoder_comparison_stats as ecs  # noqa: E402
from arima_state import pca_factors  # noqa: E402
from arima_state_interpretation import GROUPS  # noqa: E402

TAB = ROOT / "paper/paper1/tables"; TAB.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "paper/paper1/figures"; FIG.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"
ARIMA = RES / "arima_macro_state"
DATA = ROOT.parent / "project " / "datasets"
ENC = ["ARIMA", "LSTM", "Transformer"]
MODELS = ENC + ["CPZ published"]
COLORS = {"ARIMA": "#1b9e77", "LSTM": "#d95f02", "Transformer": "#7570b3", "CPZ published": "#666666"}
PRICING_NAME = {"ARIMA": "GAN-ARIMA (full)", "LSTM": "GAN-LSTM (full)", "Transformer": "GAN-Transformer (full)",
                "CPZ published": "GAN (official)"}


def f(x, d=2):
    if pd.isna(x):
        return "--"
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def table(name, caption, label, header, rows, colspec, note=None, size="\\small"):
    lines = [f"\\begin{{table}}[!htbp]\\centering{size}", f"\\caption{{{caption}}}\\label{{{label}}}",
             f"\\begin{{tabular}}{{{colspec}}}\\toprule", header + "\\\\\\midrule"]
    lines += [r + "\\\\" for r in rows]
    lines[-1] += "\\bottomrule"
    lines.append("\\end{tabular}")
    if note:
        lines.append(f"\\par\\smallskip\\parbox{{0.9\\linewidth}}{{\\footnotesize {note}}}")
    lines.append("\\end{table}")
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def sample_sizes():
    rows, tot = [], np.zeros(2)
    for split, lab, per in [("train", "Training", "1967--1986"), ("valid", "Validation", "1987--1991"),
                            ("test", "Test", "1992--2016")]:
        d = np.load(DATA / "char" / f"Char_{split}.npz")["data"]
        m = d[:, :, 0] != np.float32(-99.99); n = m.sum(1)
        rows.append(f"{lab} & {per} & {d.shape[0]} & {m.sum():,} & {n.min():,} & {n.max():,} & {int(round(n.mean())):,}")
        tot += [d.shape[0], m.sum()]
    rows.append(f"Total & 1967--2016 & {int(tot[0])} & {int(tot[1]):,} & & &")
    table("app_sample", "Sample sizes.", "tab:app_sample",
          "Period & Dates & Months & Stock-months & Min stocks & Max stocks & Mean stocks", rows, "llrrrrr",
          "Stocks enter a month only if all 46 characteristics are available. The macroeconomic data contain "
          "178 series observed in each of the 600 months.")


def macro_groups():
    m = pd.read_parquet(RES / "macro/macro_lstm_input.parquet")
    cols = [c for c in m.columns if c != "date"]
    assigned = {v for vs in GROUPS.values() for v in vs.split()}
    rows = [f"{g} & {len([v for v in vs.split() if v in cols])}" for g, vs in GROUPS.items()]
    rows.append(f"Aggregate firm characteristics & {len([c for c in cols if c not in assigned])}")
    rows.append(f"Total & {len(cols)}")
    table("app_macro_groups", "Groups of the 178 macroeconomic series.", "tab:app_macro_groups",
          "Group & Series", rows, "lr",
          "Groups follow the FRED-MD classification of \\citet{mccracken2016fred}; the Welch--Goyal predictors and "
          "cross-sectional averages of the 46 firm characteristics complete the set of \\citet{chen2024deep}.")


def arima_orders():
    o4 = pd.read_csv(ARIMA / "tables/arima_orders_4.csv")
    o32 = pd.read_csv(ARIMA / "tables/arima_orders_32.csv")
    counts = o32["order"].value_counts()
    fmt = lambda o: "ARIMA" + o.replace(" ", "")
    rows = [f"Factor {i + 1} & {fmt(o)}" for i, o in enumerate(o4["order"])]
    rows.append("\\midrule\\multicolumn{2}{l}{\\emph{Adversary states (32 factors): number of factors by order}}")
    rows += [f"{fmt(o)} & {c}" for o, c in counts.items()]
    table("app_arima_orders", "Selected ARIMA orders.", "tab:app_arima_orders", "Component & Order", rows, "lr",
          "Orders $(p,0,q)$ with $p,q\\le 2$ chosen by AIC on 1967--1986, excluding fits whose AR and MA roots "
          "nearly cancel.")


def factor_interpretation():
    d = pd.read_csv(ARIMA / "tables/factor_interpretation.csv")
    piv = d.pivot(index="group", columns="factor", values="share")
    piv = piv.loc[piv.max(1).sort_values(ascending=False).index]
    ve = d.groupby("factor").variance_explained.first()
    rows = [f"{g} & " + " & ".join(f(v) for v in piv.loc[g]) for g in piv.index]
    rows.append("\\midrule Variance explained (training) & " + " & ".join(f(v, 3) for v in ve))
    table("app_factor_groups", "Composition of the four SDF macroeconomic factors.", "tab:app_factor_groups",
          "Group & Factor 1 & Factor 2 & Factor 3 & Factor 4", rows, "lcccc",
          "Share of each factor's squared principal-component loadings by group of series (columns sum to one). "
          "Loadings are estimated on the training period.")
    t = pd.read_csv(ARIMA / "tables/factor_top_loadings.csv")
    rows = []
    for k in range(1, 5):
        sub = t[t.factor == k].head(6)
        rows.append(f"{k} & " + ", ".join(f"\\texttt{{{v.replace('&', chr(92) + '&').replace('_', chr(92) + '_')}}} ({f(l)})"
                                          for v, l in zip(sub.variable, sub.loading)))
    table("app_factor_top", "Largest loadings of the four SDF macroeconomic factors.", "tab:app_factor_top",
          "Factor & Six largest loadings (absolute value)", rows, "lp{0.82\\linewidth}", size="\\footnotesize")


def seeds():
    mp = pd.concat([pd.read_csv(RES / "paper_matched_full_schedule/tables/member_performance.csv"),
                    pd.read_csv(ARIMA / "tables/member_performance.csv")])
    piv = {s: mp[mp.split == s].pivot(index="seed", columns="architecture", values="monthly_sharpe")[ENC]
           for s in ("validation", "test")}
    rows = [f"{seed} & " + " & ".join(f(piv["validation"].loc[seed, e]) for e in ENC) + " & "
            + " & ".join(f(piv["test"].loc[seed, e]) for e in ENC) for seed in piv["test"].index]
    rows.append("\\midrule Mean & " + " & ".join(f(piv["validation"][e].mean()) for e in ENC) + " & "
                + " & ".join(f(piv["test"][e].mean()) for e in ENC))
    rows.append("Standard deviation & " + " & ".join(f(piv["validation"][e].std()) for e in ENC) + " & "
                + " & ".join(f(piv["test"][e].std()) for e in ENC))
    split = ecs.load()
    ens_val = [ecs.sr(split[e].to_numpy()[240:300]) for e in ENC]
    ens_test = [ecs.sr(split[e].to_numpy()[300:]) for e in ENC]
    rows.append("Nine-seed ensemble & " + " & ".join(f(v) for v in ens_val) + " & " + " & ".join(f(v) for v in ens_test))
    table("app_seeds", "Monthly Sharpe ratios of individual seeds.", "tab:app_seeds",
          "& \\multicolumn{3}{c}{Validation} & \\multicolumn{3}{c}{Test}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}"
          "Seed & ARIMA & LSTM & Transformer & ARIMA & LSTM & Transformer", rows, "lcccccc",
          "Each seed is trained with the full schedule; the ensemble averages the raw weights of the nine members.")
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, e in enumerate(ENC):
        v = piv["test"][e].to_numpy()
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color=COLORS[e], s=18, alpha=0.8)
        ax.scatter([i + 0.3], [ens_test[i]], marker="D", color=COLORS[e], s=40, edgecolor="k", zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(ENC); ax.set_ylabel("Test monthly Sharpe ratio")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "app_seeds.png", dpi=200); plt.close(fig)


def bootstrap_blocks():
    s = pd.read_csv(RES / "encoder_comparison/sharpe_intervals.csv")
    d = pd.read_csv(RES / "encoder_comparison/sharpe_differences.csv")
    rows = []
    for m in MODELS:
        g = s[s.model == m].set_index("block")
        rows.append(f"{m} & {f(g.loc[12, 'sharpe'])} & " + " & ".join(
            f"[{f(g.loc[b, 'lo'])}, {f(g.loc[b, 'hi'])}]" for b in (6, 12, 24)))
    rows.append("\\midrule\\multicolumn{5}{l}{\\emph{Differences}}")
    for _, r in d[d.block == 12].iterrows():
        g = d[(d.model_a == r.model_a) & (d.model_b == r.model_b)].set_index("block")
        rows.append(f"{r.model_a} $-$ {r.model_b} & {f(r.difference)} & " + " & ".join(
            f"[{f(g.loc[b, 'lo'])}, {f(g.loc[b, 'hi'])}]" for b in (6, 12, 24)))
    table("app_bootstrap", "Block-bootstrap intervals for test Sharpe ratios by block length.", "tab:app_bootstrap",
          "& Estimate & 6 months & 12 months & 24 months", rows, "lcccc",
          "Basic 95\\% intervals from a paired circular block bootstrap with 10,000 draws.", size="\\footnotesize")
    # Bootstrap distribution figure of the three encoder differences (12-month blocks).
    x = ecs.load().iloc[300:][ENC].to_numpy(); T = len(x)
    rng = np.random.default_rng(12)
    idx = ecs.boot_idx(rng, T, 12, 10000)
    S = ecs.sr(x[idx], axis=1)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for (i, j), c in zip([(1, 0), (0, 2), (1, 2)], ["#d95f02", "#1b9e77", "#7570b3"]):
        ax.hist(S[:, i] - S[:, j], bins=60, histtype="step", lw=1.4, color=c, density=True,
                label=f"{ENC[i]} $-$ {ENC[j]}")
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Bootstrap difference in test Sharpe ratio")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "app_bootstrap.png", dpi=200); plt.close(fig)


def pricing_robustness():
    b = pd.read_csv(RES / "pricing_metrics/pricing_bootstrap.csv")
    names = {v: k for k, v in PRICING_NAME.items()}
    names.update({"LS": "LS", "EN": "EN", "FFN": "FFN", "GAN-LSTM (reduced)": "LSTM, reduced schedule",
                  "GAN-Transformer (reduced)": "Transformer, reduced schedule"})
    order = [PRICING_NAME[m] for m in MODELS] + ["GAN-LSTM (reduced)", "GAN-Transformer (reduced)", "LS", "EN", "FFN"]
    rows = []
    for m in order:
        g = b[b.model == m].set_index("metric")
        if g.empty:
            continue
        rows.append(f"{names[m]} & " + " & ".join(
            f"{f(g.loc[k, 'estimate'], 3)} [{f(g.loc[k, 'pct_lo'], 3)}, {f(g.loc[k, 'pct_hi'], 3)}]"
            for k in ("EV", "XS_R2", "XS_R2_weighted")))
    table("app_pricing", "Pricing statistics with bootstrap intervals, test period.", "tab:app_pricing",
          "Model & EV & XS-$R^2$ & Weighted XS-$R^2$", rows, "lccc",
          "Estimates average two independent five-network loading ensembles. Brackets give 95\\% percentile "
          "intervals from a circular block bootstrap with 12-month blocks, holding the loadings fixed.",
          size="\\footnotesize")


def regimes():
    r = pd.read_csv(RES / "time_regime/regime_differences.csv")
    rows = [f"{reg} ({int(g.months)}) & {g.model_a} $-$ {g.model_b} & {f(g.difference)} & [{f(g.basic_lo)}, {f(g.basic_hi)}]"
            for reg, g in zip(r.regime, r.itertuples())]
    table("app_regimes", "Differences in Sharpe ratios between encoders by regime.", "tab:app_regimes",
          "Regime (months) & Comparison & Difference & 95\\% interval", rows, "llcc",
          "Basic intervals from a circular block bootstrap with 12-month blocks within each regime.",
          size="\\footnotesize")
    s = pd.read_csv(RES / "time_regime/regime_sharpe.csv")
    regs = ["Expansion", "Recession", "Low volatility", "High volatility"]
    fig, ax = plt.subplots(figsize=(7, 3))
    w = 0.2
    for i, m in enumerate(MODELS):
        v = [s[(s.regime == g) & (s.model == m)].sharpe.iloc[0] for g in regs]
        ax.bar(np.arange(4) + (i - 1.5) * w, v, w, color=COLORS[m], label=m)
    ax.set_xticks(range(4)); ax.set_xticklabels(regs); ax.set_ylabel("Monthly Sharpe ratio")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "app_regimes.png", dpi=200); plt.close(fig)


def ff5():
    a = pd.read_csv(RES / "encoder_comparison/ff5_alphas.csv").set_index("model")
    rows = []
    for m in MODELS:
        r = a.loc[m]
        rows.append(f"{m} & {f(r.alpha_monthly_per_unit_vol)} ({f(r.alpha_t_nw, 1)}) & " + " & ".join(
            f"{f(r['beta_' + k])} ({f(r['t_' + k], 1)})" for k in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"])
            + f" & {f(r.r2)}")
    table("app_ff5", "Fama--French five-factor regressions of the SDF factors, test period.", "tab:app_ff5",
          "Model & Alpha & Mkt & SMB & HML & RMW & CMA & $R^2$", rows, "lccccccc",
          "SDF factors are scaled to unit volatility. Newey--West $t$-statistics with six lags in parentheses.",
          size="\\footnotesize")


def scree():
    m = pd.read_parquet(RES / "macro/macro_lstm_input.parquet")
    X = m.drop(columns="date").to_numpy(np.float32).astype(np.float64)
    tr = X[:240] - X[:240].mean(0)
    sv = np.linalg.svd(tr, compute_uv=False) ** 2
    share = sv / sv.sum()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(np.arange(1, 33), share[:32], color="#1b9e77")
    ax.plot(np.arange(1, 33), np.cumsum(share[:32]), color="k", lw=1)
    ax.axvline(4.5, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Principal component"); ax.set_ylabel("Share of variance (bars) / cumulative (line)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "app_scree.png", dpi=200); plt.close(fig)
    print("cumulative share 4 / 32:", round(share[:4].sum(), 3), round(share[:32].sum(), 3))


def main():
    for step in (sample_sizes, macro_groups, arima_orders, factor_interpretation, seeds, bootstrap_blocks,
                 pricing_robustness, regimes, ff5, scree):
        step()
        print("done", step.__name__)


if __name__ == "__main__":
    main()

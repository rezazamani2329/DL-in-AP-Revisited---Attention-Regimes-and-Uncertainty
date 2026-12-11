"""Figures for paper 1: ARIMA macro states over time, and cumulative SDF returns.
Outputs to paper/paper1/figures/.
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
from arima_state import build_arima_states  # noqa: E402
import encoder_comparison_stats as ecs  # noqa: E402

FIG = ROOT / "paper/paper1/figures"
USREC = ROOT.parent / "Deep-Learning-in-Asset-Pricing_-Replication-project/data/external/usrec_fred.csv"
COLORS = {"ARIMA": "#1b9e77", "LSTM": "#d95f02", "Transformer": "#7570b3", "CPZ published": "#666666"}


def shade(ax, dates, rec):
    on = None
    for d, r in zip(dates, rec):
        if r and on is None:
            on = d
        if not r and on is not None:
            ax.axvspan(on, d, color="0.88", lw=0); on = None


def main():
    m = pd.read_parquet(ROOT / "results/macro/macro_lstm_input.parquet")
    dates = pd.to_datetime(m["date"])
    X = m.drop(columns="date").to_numpy(dtype=np.float32)  # as in training
    out = build_arima_states(X, 4)
    states = out[0] if isinstance(out, tuple) else out
    rec = pd.read_csv(USREC); rec.columns = ["date", "usrec"]; rec["date"] = pd.to_datetime(rec["date"])
    r = pd.Series(dates).to_frame("date").merge(rec, on="date", how="left")["usrec"].fillna(0).to_numpy()
    names = ["1: Real activity", "2: Aggregate profitability", "3: Valuation and credit", "4: Aggregate value ratios"]
    fig, axes = plt.subplots(4, 1, figsize=(8, 6.5), sharex=True)
    for k, ax in enumerate(axes):
        shade(ax, dates, r)
        ax.plot(dates, states[:, k], color="#1b9e77", lw=1)
        ax.axvline(pd.Timestamp("1987-01-01"), color="k", lw=0.6, ls=":")
        ax.axvline(pd.Timestamp("1992-01-01"), color="k", lw=0.6, ls=":")
        ax.set_ylabel(names[k], fontsize=8); ax.set_ylim(-1.05, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "arima_states.png", dpi=200); plt.close(fig)

    f = ecs.load().iloc[300:].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for mname in ["ARIMA", "LSTM", "Transformer", "CPZ published"]:
        x = f[mname] / f[mname].std() * 0.15 / np.sqrt(12)       # scaled to 15% annual volatility
        ax.plot(f["date"], np.log1p(x).cumsum(), color=COLORS[mname], lw=1.4,
                ls="--" if mname == "CPZ published" else "-", label=mname)
    ax.set_ylabel("Cumulative log return\n(15% annual volatility)")
    ax.legend(frameon=False, ncol=4, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "cumulative_returns.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()

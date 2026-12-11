"""Time variation, regimes and seed dispersion for the three macro-state encoders.

Models: full-schedule GAN with ARIMA, LSTM and Transformer macro states (9-seed
ensembles) and the authors' published SDF. Test period 1992-2016 only.

Outputs in results/time_regime/:
  rolling_sharpe.csv, rolling_sharpe.png   trailing 60-month monthly Sharpe ratios
  subperiod_sharpe.csv                     1992-2003 vs 2004-2016, with bootstrap intervals
  regime_sharpe.csv                        NBER recession/expansion, high/low lagged volatility
  regime_differences.csv                   paired block-bootstrap intervals for model gaps by regime
  seed_dispersion.csv                      test Sharpe across the nine seeds of each encoder
Regime labels come from results/regime_analysis/tables/monthly_regime_labels.csv
(NBER USREC; lagged 12-month market volatility, threshold = training-period median).
"""
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "time_regime"
OUT.mkdir(parents=True, exist_ok=True)
DRAWS, BLOCK = 5000, 12


def sr(x):
    return x.mean() / x.std()


def load():
    d = pd.read_csv(ROOT / "results/paper_matched_full_schedule/factors/transformer_lstm_comparison.csv",
                    parse_dates=["date"])
    a = pd.read_csv(ROOT / "results/arima_macro_state/factors/arima_ensemble.csv", parse_dates=["date"])
    o = pd.read_csv(ROOT / "results/tables/gan_official_sdf_comparison.csv", parse_dates=["date"])
    f = pd.DataFrame({"date": d["date"], "ARIMA": a["gan_arima"].values, "LSTM": d["gan_lstm_matched"].values,
                      "Transformer": d["gan_transformer"].values})
    o["date"] = o["date"].dt.to_period("M").dt.to_timestamp()
    f = f.merge(o[["date", "official_sdf"]].rename(columns={"official_sdf": "CPZ published"}), on="date")
    return f.iloc[300:].reset_index(drop=True)


def block_index(rng, T):
    nb = int(np.ceil(T / BLOCK))
    starts = rng.integers(0, T, nb)
    return ((starts[:, None] + np.arange(BLOCK)).ravel() % T)[:T]


def main():
    f = load()
    labels = pd.read_csv(ROOT / "results/regime_analysis/tables/monthly_regime_labels.csv", parse_dates=["date"])
    f = f.merge(labels[["date", "business_cycle", "volatility_regime"]], on="date", how="left")
    assert len(f) == 300 and f["business_cycle"].notna().all()
    models = ["ARIMA", "LSTM", "Transformer", "CPZ published"]
    rng = np.random.default_rng(0)

    # Rolling 60-month Sharpe.
    roll = pd.DataFrame({"date": f["date"]})
    for m in models:
        roll[m] = f[m].rolling(60).mean() / f[m].rolling(60).std(ddof=0)
    roll.dropna().to_csv(OUT / "rolling_sharpe.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for m, ls in zip(models, ["-", "-", "-", "--"]):
        ax.plot(roll["date"], roll[m], ls, label=m, lw=1.4)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Trailing 60-month Sharpe (monthly)")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "rolling_sharpe.png", dpi=200); plt.close(fig)

    # Subperiods with paired bootstrap of the drop.
    early = f["date"] < "2004-01-01"
    rows = []
    for m in models:
        x = f[m].to_numpy()
        e, l = sr(x[early.values]), sr(x[~early.values])
        D = []
        for _ in range(DRAWS):
            ie = block_index(rng, early.sum()); il = block_index(rng, (~early).sum())
            D.append(sr(x[early.values][ie]) - sr(x[~early.values][il]))
        q = np.quantile(D, [0.025, 0.975]); d0 = e - l
        rows.append(dict(model=m, sharpe_1992_2003=e, sharpe_2004_2016=l, drop=d0,
                         drop_lo=2 * d0 - q[1], drop_hi=2 * d0 - q[0]))
    pd.DataFrame(rows).to_csv(OUT / "subperiod_sharpe.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # Regimes.
    rrows, drows = [], []
    for col in ["business_cycle", "volatility_regime"]:
        for reg, g in f.groupby(col):
            for m in models:
                rrows.append(dict(split=col, regime=reg, months=len(g), model=m,
                                  mean=g[m].mean(), vol=g[m].std(), sharpe=sr(g[m].to_numpy())))
            T = len(g)
            for a, b in itertools.combinations(["ARIMA", "LSTM", "Transformer"], 2):
                xa, xb = g[a].to_numpy(), g[b].to_numpy()
                d0 = sr(xa) - sr(xb)
                D = [sr(xa[i]) - sr(xb[i]) for i in (block_index(rng, T) for _ in range(DRAWS))]
                q = np.quantile(D, [0.025, 0.975])
                drows.append(dict(split=col, regime=reg, months=T, model_a=a, model_b=b, difference=d0,
                                  basic_lo=2 * d0 - q[1], basic_hi=2 * d0 - q[0]))
    pd.DataFrame(rrows).to_csv(OUT / "regime_sharpe.csv", index=False)
    pd.DataFrame(drows).to_csv(OUT / "regime_differences.csv", index=False)
    print(pd.DataFrame(rrows).pivot_table(index=["split", "regime", "months"], columns="model",
                                          values="sharpe").round(3).to_string())
    print(pd.DataFrame(drows).round(3).to_string(index=False))

    # Seed dispersion.
    mp = pd.concat([pd.read_csv(ROOT / "results/paper_matched_full_schedule/tables/member_performance.csv"),
                    pd.read_csv(ROOT / "results/arima_macro_state/tables/member_performance.csv")])
    mp = mp[mp["split"] == "test"]
    disp = mp.groupby("architecture")["monthly_sharpe"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    disp.to_csv(OUT / "seed_dispersion.csv", index=False)
    print(disp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Summary statistics for the encoder comparison (paper 1, Section 5).

For the full-schedule GAN with ARIMA, LSTM and Transformer macro states and the authors'
published SDF (test period 1992-2016):
  - monthly Sharpe ratios with 95% basic block-bootstrap intervals (blocks 6, 12, 24),
  - pairwise Sharpe differences with basic pointwise and simultaneous (max-|t|) intervals,
  - correlations between factors,
  - Fama-French five-factor alphas.
Also reports the reduced-schedule LSTM / Transformer pair for the training-budget check.
Outputs: results/encoder_comparison/*.csv
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "encoder_comparison"
OUT.mkdir(parents=True, exist_ok=True)
DRAWS = 10000
FF5 = Path(__file__).resolve().parents[2] / "Deep-Learning-in-Asset-Pricing_-Replication-project/data/external/fama_french_5_monthly.csv"


def sr(x, axis=0):
    return x.mean(axis) / x.std(axis)


def load():
    d = pd.read_csv(ROOT / "results/paper_matched_full_schedule/factors/transformer_lstm_comparison.csv", parse_dates=["date"])
    a = pd.read_csv(ROOT / "results/arima_macro_state/factors/arima_ensemble.csv", parse_dates=["date"])
    r = pd.read_csv(ROOT / "results/paper_matched_reduced_schedule/factors/transformer_lstm_comparison.csv", parse_dates=["date"])
    o = pd.read_csv(ROOT / "results/tables/gan_official_sdf_comparison.csv", parse_dates=["date"])
    f = pd.DataFrame({"date": d["date"].dt.to_period("M").dt.to_timestamp(),
                      "ARIMA": a["gan_arima"].values, "LSTM": d["gan_lstm_matched"].values,
                      "Transformer": d["gan_transformer"].values,
                      "LSTM (reduced)": r["gan_lstm_matched"].values,
                      "Transformer (reduced)": r["gan_transformer"].values,
                      "CPZ published": o["official_sdf"].values})
    return f


def boot_idx(rng, T, block, draws):
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T, (draws, nb))
    return ((starts[:, :, None] + np.arange(block)).reshape(draws, -1) % T)[:, :T]


def main():
    f = load()
    test = f.iloc[300:].reset_index(drop=True)
    main_models = ["ARIMA", "LSTM", "Transformer", "CPZ published"]
    X = test[main_models].to_numpy()
    T = len(X)
    rows, drows = [], []
    for block in (6, 12, 24):
        rng = np.random.default_rng(block)
        idx = boot_idx(rng, T, block, DRAWS)
        S = sr(X[idx], axis=1)                       # draws x models
        s0 = sr(X)
        for j, m in enumerate(main_models):
            q = np.quantile(S[:, j], [0.025, 0.975])
            rows.append(dict(block=block, model=m, sharpe=s0[j], lo=2 * s0[j] - q[1], hi=2 * s0[j] - q[0],
                             boot_se=S[:, j].std()))
        pairs = list(itertools.combinations(range(len(main_models)), 2))
        D = np.column_stack([S[:, i] - S[:, j] for i, j in pairs])
        d0 = np.array([s0[i] - s0[j] for i, j in pairs])
        se = D.std(0)
        crit = np.quantile(np.abs((D - d0) / se).max(1), 0.95)
        for k, (i, j) in enumerate(pairs):
            q = np.quantile(D[:, k], [0.025, 0.975])
            drows.append(dict(block=block, model_a=main_models[i], model_b=main_models[j], difference=d0[k],
                              lo=2 * d0[k] - q[1], hi=2 * d0[k] - q[0],
                              simul_lo=d0[k] - crit * se[k], simul_hi=d0[k] + crit * se[k],
                              corr=np.corrcoef(X[:, i], X[:, j])[0, 1]))
    pd.DataFrame(rows).to_csv(OUT / "sharpe_intervals.csv", index=False)
    pd.DataFrame(drows).to_csv(OUT / "sharpe_differences.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(drows).round(3).to_string(index=False))

    # Split Sharpe ratios, all models.
    splits = {"train": (0, 240), "validation": (240, 300), "test": (300, 600)}
    tab = pd.DataFrame({s: {m: sr(f[m].to_numpy()[a:b]) for m in f.columns[1:]} for s, (a, b) in splits.items()})
    tab.to_csv(OUT / "split_sharpe.csv")
    print(tab.round(3))

    # FF5 alphas.
    ff = pd.read_csv(FF5, parse_dates=["date"])
    ff["date"] = ff["date"].dt.to_period("M").dt.to_timestamp()
    t = test.merge(ff, on="date")
    Z = np.column_stack([np.ones(len(t)), t[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].to_numpy()])
    arows = []
    for m in main_models + ["LSTM (reduced)", "Transformer (reduced)"]:
        y = t[m].to_numpy() / t[m].std()           # scale to unit volatility
        b, *_ = np.linalg.lstsq(Z, y, rcond=None)
        e = y - Z @ b
        # Newey-West (6 lags) standard error of the intercept.
        n, L = len(y), 6
        XtX_inv = np.linalg.inv(Z.T @ Z)
        u = Z * e[:, None]
        S = u.T @ u
        for l in range(1, L + 1):
            G = u[l:].T @ u[:-l]
            S += (1 - l / (L + 1)) * (G + G.T)
        V = XtX_inv @ S @ XtX_inv
        se = np.sqrt(np.diag(V))
        row = dict(model=m, alpha_monthly_per_unit_vol=b[0], alpha_t_nw=b[0] / se[0],
                   r2=1 - e.var() / y.var(), mkt_beta=b[1])
        for j, f5 in enumerate(["Mkt-RF", "SMB", "HML", "RMW", "CMA"], start=1):
            row[f"beta_{f5}"] = b[j]; row[f"t_{f5}"] = b[j] / se[j]
        arows.append(row)
    a = pd.DataFrame(arows)
    a.to_csv(OUT / "ff5_alphas.csv", index=False)
    print(a.round(3).to_string(index=False))
    print("test corr\n", test[main_models + ["LSTM (reduced)", "Transformer (reduced)"]].corr().round(2))


if __name__ == "__main__":
    main()

"""Explained variation (EV), cross-sectional R^2 (XS-R^2) and pricing errors for saved SDF factors.

Follows the evaluation logic of Chen, Pelger and Zhu: for each SDF factor F, conditional loadings
beta_{t,i} is proportional to E_t[R_{t+1,i} F_{t+1}] and is estimated, as in the authors' code
(create_RF_data.py / model_RtnFcst.py), by a [32,16,8] feedforward network of the 46 characteristics fit
by unweighted MSE to the target R_{t+1,i} * F_{t+1} (trained on 1967-1986, early-stopped on 1987-1991).
As in the authors' decomposeReturn, the systematic part is the month-by-month cross-sectional projection
R_hat_t = (beta_t'R_t / beta_t'beta_t) beta_t, and eps = R - R_hat.
Residuals are eps = R - beta * F.

    EV    = 1 - mean_t[ mean_i eps^2 ] / mean_t[ mean_i R^2 ]
    XS-R2 = 1 - mean_i[ mean_t(eps)^2 ] / mean_i[ mean_t(R)^2 ]             (equal-weighted stocks)
    XS-R2 (weighted) uses weights T_i, as in the authors' calculateStatistics.

Pricing errors are also reported for equal-weighted top-minus-bottom decile spreads on six characteristics:
the intercept (alpha) of a time-series regression of the spread on F within the test split.

Usage: python scripts/pricing_metrics.py [--datasets PATH] [--quick]
Outputs: results/pricing_metrics/{pricing_metrics.csv, decile_alphas.csv}
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": (0, 240), "validation": (240, 300), "test": (300, 600)}
DATES = pd.date_range("1967-01-01", periods=600, freq="MS")


def load_panel(datasets):
    xs, rs, months, slots = [], [], [], []
    offset = 0
    names = None
    for part in ["train", "valid", "test"]:
        with np.load(Path(datasets) / "char" / f"Char_{part}.npz", allow_pickle=True) as a:
            data = a["data"].astype(np.float32)
            names = [v.decode() if isinstance(v, bytes) else str(v) for v in a["variable"]]
        mask = data[:, :, 0] != np.float32(-99.99)
        m, s = np.nonzero(mask)
        xs.append(data[m, s, 1:]); rs.append(data[m, s, 0]); months.append(m + offset); slots.append(s)
        offset += data.shape[0]
    assert offset == 600
    return dict(x=np.concatenate(xs), r=np.concatenate(rs), month=np.concatenate(months),
                slot=np.concatenate(slots), names=names[1:])


def load_factors():
    f = pd.read_csv(ROOT / "results/factors/final_all_model_factor_returns.csv", parse_dates=["date"])
    wide = f.pivot(index="date", columns="model", values="factor_return")
    arch = pd.read_csv(ROOT / "results/paper_matched_reduced_schedule/factors/transformer_lstm_comparison.csv",
                       parse_dates=["date"]).set_index("date")
    wide["GAN-LSTM (reduced)"] = arch["gan_lstm_matched"]
    wide["GAN-Transformer (reduced)"] = arch["gan_transformer"]
    full = ROOT / "results/paper_matched_full_schedule/factors/transformer_lstm_comparison.csv"
    if full.exists():
        a = pd.read_csv(full, parse_dates=["date"]).set_index("date")
        wide["GAN-LSTM (full)"] = a["gan_lstm_matched"]
        wide["GAN-Transformer (full)"] = a["gan_transformer"]
    arima = ROOT / "results/arima_macro_state/factors/arima_ensemble.csv"
    if arima.exists():
        a = pd.read_csv(arima, parse_dates=["date"]).set_index("date")
        wide["GAN-ARIMA (full)"] = a["gan_arima"]
    off_path = next((p for p in [ROOT / "results/tables/gan_official_sdf_comparison.csv",
                                 ROOT.parent / "project /github/Deep-Learning-in-Asset-Pricing_-Replication-project/results/tables/gan_official_sdf_comparison.csv"]
                     if p.exists()), None)
    if off_path is not None:
        o = pd.read_csv(off_path, parse_dates=["date"]).set_index("date")
        wide["GAN (official)"] = o["official_sdf"]
    wide.index = wide.index.to_period("M").to_timestamp()
    wide = wide.reindex(DATES)
    assert wide.notna().all().all(), wide.isna().sum()
    return wide


class BetaNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.05), nn.Linear(32, 16), nn.ReLU(),
                               nn.Dropout(0.05), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def fit_beta(x, y, month, seed=0, epochs=60):
    """Unweighted MSE fit of y = R*F on characteristics; early stopping on validation."""
    torch.manual_seed(seed); shuffle_rng = np.random.default_rng(seed)
    tr = month < 240; va = (month >= 240) & (month < 300)
    X = torch.tensor(x); Y = torch.tensor(y, dtype=torch.float32); 
    net = BetaNet(x.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    idx = np.nonzero(tr)[0]; vidx = torch.tensor(np.nonzero(va)[0])
    best, best_state, bad = np.inf, None, 0
    for _ in range(epochs):
        net.train(); shuffle_rng.shuffle(idx)
        for s in range(0, len(idx), 8192):
            b = torch.tensor(idx[s:s + 8192])
            opt.zero_grad(); loss = ((net(X[b]) - Y[b]) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(X[vidx]) - Y[vidx]) ** 2).mean())
        if v < best - 1e-12:
            best, bad = v, 0; best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        return np.concatenate([net(X[s:s + 262144]).numpy() for s in range(0, len(X), 262144)])


def ev_xs(r, eps, month, slot, a, b):
    sel = (month >= a) & (month < b)
    m, s, rr, ee = month[sel], slot[sel], r[sel].astype(np.float64), eps[sel]
    T = b - a
    n_t = np.bincount(m - a, minlength=T)
    ev = 1 - np.mean(np.bincount(m - a, ee ** 2, T) / n_t) / np.mean(np.bincount(m - a, rr ** 2, T) / n_t)
    ids, inv = np.unique(s, return_inverse=True)
    Ti = np.bincount(inv)
    me = np.bincount(inv, ee) / Ti; mr = np.bincount(inv, rr) / Ti
    xs = 1 - np.mean(me ** 2) / np.mean(mr ** 2)
    xs_w = 1 - np.sum(Ti * me ** 2) / np.sum(Ti * mr ** 2)
    return ev, xs, xs_w


def decile_alphas(panel, F, names, a, b, chars=("st_rev", "r12_2", "lme", "beme", "suv", "sue")):
    rows = []
    month, r, x = panel["month"], panel["r"], panel["x"]
    sel = (month >= a) & (month < b)
    lower = [n.lower() for n in names]
    for c in [c for c in chars if c in lower]:
        j = lower.index(c)
        dec = np.clip(np.floor((x[sel, j] + 0.5) * 10).astype(int), 0, 9)
        port = np.zeros((b - a, 10))
        cnt = np.zeros((b - a, 10))
        np.add.at(port, (month[sel] - a, dec), r[sel]); np.add.at(cnt, (month[sel] - a, dec), 1)
        port = port / np.maximum(cnt, 1)
        spread = port[:, 9] - port[:, 0]
        f = F[a:b]
        X = np.column_stack([np.ones(b - a), f])
        coef, *_ = np.linalg.lstsq(X, spread, rcond=None)
        resid = spread - X @ coef
        se = np.sqrt(resid.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0])
        rows.append(dict(characteristic=c, spread_mean=spread.mean(),
                         spread_t=spread.mean() / (spread.std(ddof=1) / np.sqrt(b - a)),
                         alpha=coef[0], alpha_t=coef[0] / se, beta=coef[1],
                         ts_r2=1 - resid.var() / spread.var()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=str(ROOT.parent / "project " / "datasets"))
    ap.add_argument("--quick", action="store_true", help="only GAN models, fewer epochs")
    ap.add_argument("--beta-seed", type=int, default=0, help="seed of the (first) beta network")
    ap.add_argument("--beta-ensemble", type=int, default=1,
                    help="average loadings over this many beta networks (seeds beta-seed, beta-seed+1, ...)")
    ap.add_argument("--save-resid", action="store_true",
                    help="save test-period pricing residuals per model (for the bootstrap)")
    ap.add_argument("--only", default="", help="comma-separated model names; results merged into existing CSVs")
    args = ap.parse_args()
    out = ROOT / "results/pricing_metrics"; (out / "residuals").mkdir(parents=True, exist_ok=True)
    panel = load_panel(args.datasets); factors = load_factors()
    models = [c for c in factors.columns if (not args.quick or "GAN" in c)]
    if args.only:
        wanted = [m.strip() for m in args.only.split(",")]
        missing = set(wanted) - set(factors.columns)
        assert not missing, f"unknown models: {missing}"
        models = wanted
    rows, drows = [], []
    for name in models:
        F = factors[name].to_numpy()
        Fi = F[panel["month"]].astype(np.float32)
        y = (panel["r"] * Fi * 50).astype(np.float32)
        beta = np.mean([fit_beta(panel["x"], y, panel["month"], seed=args.beta_seed + k,
                                 epochs=15 if args.quick else 60).astype(np.float64)
                        for k in range(args.beta_ensemble)], axis=0)
        r64 = panel["r"].astype(np.float64); m = panel["month"]
        lam = np.bincount(m, beta * r64, 600) / np.bincount(m, beta * beta, 600)
        eps = r64 - lam[m] * beta
        if args.save_resid:
            a, b = SPLITS["test"]; sel = (m >= a) & (m < b)
            tag = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
            np.savez_compressed(out / "residuals" / f"{tag}__seed{args.beta_seed}_ens{args.beta_ensemble}.npz", eps=eps[sel].astype(np.float32),
                                r=panel["r"][sel], month=m[sel] - a, slot=panel["slot"][sel], model=name)
        for split, (a, b) in SPLITS.items():
            ev, xs, xs_w = ev_xs(panel["r"], eps, panel["month"], panel["slot"], a, b)
            rows.append(dict(model=name, split=split, EV=ev, XS_R2=xs, XS_R2_weighted=xs_w))
            if split == "test":
                for d in decile_alphas(panel, F, panel["names"], a, b):
                    drows.append(dict(model=name, split=split, **d))
        print(name, [f"{r['split']}: EV={r['EV']:.3f} XS={r['XS_R2']:.3f} XSw={r['XS_R2_weighted']:.3f}" for r in rows if r['model'] == name], flush=True)
    new_rows, new_drows = pd.DataFrame(rows), pd.DataFrame(drows)
    if args.only:
        for fname, new in [("pricing_metrics.csv", new_rows), ("decile_alphas.csv", new_drows)]:
            path = out / fname
            if path.exists():
                old = pd.read_csv(path)
                new = pd.concat([old[~old["model"].isin(models)], new], ignore_index=True)
            new.to_csv(path, index=False)
    else:
        new_rows.to_csv(out / "pricing_metrics.csv", index=False)
        new_drows.to_csv(out / "decile_alphas.csv", index=False)


if __name__ == "__main__":
    main()

"""Post-publication test: the trained ARIMA, LSTM and Transformer GANs (9 seeds each),
unchanged, applied to 2017-2025.

Inputs
  - 1967-2016: CPZ's released stock and macro data, exactly as in training.
  - 2017-2025: our rebuild of CPZ's data (scripts/newdata). Each of the 178 macro series
    is linked to CPZ's units by an OLS fit of CPZ's series on ours over 1967-2016, then
    standardized with CPZ's training-period moments, as in training.
No parameter is re-estimated: GAN weights, PCA loadings, ARIMA parameters and the
standardization all come from 1967-1986 (and 1987-1991 for checkpoint selection).
The Transformer's sinusoidal position encoding is extended from 600 to 708 months
by the same formula. The 1992-2016 results are recomputed as a check.
"""
import os, sys
from pathlib import Path
# Robustness checks (environment variable CHECK): "stocks" evaluates 1992-2016 on our rebuilt
# stock panel, "macro" feeds our linked macro series for 1992-2016, "both" does both.
CHECK = os.environ.get("CHECK", "")
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(ROOT / "scripts" / "newdata"))
import transformer_gan_paper as tgp
from arima_state import make_gan_factory
from macro_build import cpz_frame

DATA = Path("/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets")
NEW = Path("/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new")
OUT = ROOT / "results" / ("frozen_oos_2017_2025" + (f"_check_{CHECK}" if CHECK else ""))
for d in ("tables", "factors"): (OUT / d).mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
SEEDS = range(42, 51)
T0, T1 = 600, 708
SPLITS = {"train": (0, 240), "validation": (240, 300), "test": (300, 600), "post": (600, 708)}
DATES = pd.date_range("1967-01-01", "2025-12-01", freq="MS")

# ---- macro: CPZ 1967-2016, linked rebuild 2017-2025, CPZ training standardization
C, var = cpz_frame()
O = pd.read_parquet(NEW / "macro_all.parquet")[var]
link = []
for v in var:
    x, y = O[v].reindex(C.index), C[v]; ok = x.notna() & y.notna()
    b, a = np.polyfit(x[ok], y[ok], 1)
    link.append((v, a, b, np.corrcoef(x[ok], y[ok])[0, 1]))
link = pd.DataFrame(link, columns=["var", "intercept", "slope", "corr"]).set_index("var")
link.to_csv(OUT / "tables" / "macro_link.csv")
post = O.loc["2017-01":"2025-12"].ffill()
post = post * link.slope + link.intercept
M = np.vstack([C.values, post.values])
if CHECK in ("macro", "both"):
    ours = (O.reindex(C.index) * link.slope + link.intercept).values
    M[300:600] = np.where(np.isfinite(ours[300:600]), ours[300:600], M[300:600])
mu, sd = C.values[:240].mean(0), C.values[:240].std(0)
M = ((M - mu) / sd).astype(np.float32)
ref = pd.read_parquet(ROOT / "results/macro/macro_lstm_input.parquet").drop(columns="date").values
assert np.abs(M[:300] - ref[:300]).max() < 1e-4, "1967-2016 macro input differs from training input"
macro = torch.tensor(M).unsqueeze(0)

# ---- stock panels
def panel(path, a, b):
    return tgp.load_panel(path, DATES[a:b], torch.device("cpu"))
P = {"train": panel(DATA / "char/Char_train.npz", 0, 240), "validation": panel(DATA / "char/Char_valid.npz", 240, 300),
     "test": panel((NEW if CHECK in ("stocks", "both") else DATA) / ("Char_test.npz" if CHECK in ("stocks", "both") else "char/Char_test.npz"), 300, 600), "post": panel(NEW / "Char_new_2017_2025.npz", 600, 708)}

def pe(n, d=32):
    pos = torch.arange(n).float().unsqueeze(1); sc = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.) / d))
    p = torch.zeros(n, d); p[:, 0::2] = torch.sin(pos * sc); p[:, 1::2] = torch.cos(pos * sc); return p.unsqueeze(0)

factory = make_gan_factory(tgp.GAN, M, spec="arima")
CK = {"ARIMA": ROOT / "results/arima_macro_state/models/arima_seed_{}.pt",
      "LSTM": ROOT / "results/paper_matched_full_schedule/models/lstm_seed_{}.pt",
      "Transformer": ROOT / "results/paper_matched_full_schedule/models/transformer_seed_{}.pt"}

@torch.no_grad()
def scores(model):
    model.eval(); h = model.sdf_macro_encoder(macro)[0]
    return {s: tgp.factor_and_scores(model, P[s], h[a:b])[2].numpy() for s, (a, b) in SPLITS.items()}

def factor(w):
    out = []
    for s in SPLITS:
        m, r = P[s]["month"].numpy(), P[s]["r"].numpy()
        out.append(np.bincount(m, weights=w[s] * r, minlength=P[s]["T"]) / np.bincount(m, weights=np.abs(w[s]), minlength=P[s]["T"]))
    return np.concatenate(out)

sr = lambda x: x.mean() / x.std()
rows, ens = [], {}
for kind, path in CK.items():
    tot = None
    for seed in SEEDS:
        ck = torch.load(str(path).format(seed), weights_only=False)
        model = factory(kind)
        sdict = {k: v for k, v in ck["state_dict"].items() if not k.endswith(".states")}
        if kind == "Transformer":
            for enc in ("sdf_macro_encoder", "cond_macro_encoder"):
                sdict[f"{enc}.positions"] = pe(T1)
                getattr(model, enc).positions = pe(T1)
        missing, unexpected = model.load_state_dict(sdict, strict=False)
        assert not unexpected and all(k.endswith(".states") for k in missing), (missing, unexpected)
        w = scores(model); f = factor(w)
        for s, (a, b) in SPLITS.items():
            rows.append(dict(model=kind, seed=seed, split=s, sharpe=sr(f[a:b])))
        tot = w if tot is None else {s: tot[s] + w[s] for s in w}
        print(kind, seed, "test", round(sr(f[300:600]), 3), "2017-25", round(sr(f[600:]), 3), flush=True)
    ens[kind] = factor({s: v / len(SEEDS) for s, v in tot.items()})

members = pd.DataFrame(rows); members.to_csv(OUT / "tables" / "member_sharpe.csv", index=False)
F = pd.DataFrame(ens, index=DATES); F.index.name = "date"; F.to_csv(OUT / "factors" / "ensemble_factors.csv")

# ---- benchmarks: market excess return
ff = pd.read_parquet(NEW / "raw/ff_factors_monthly.parquet")
ff.index = pd.to_datetime(ff["date"]).dt.to_period("M").dt.to_timestamp()
mkt = ff.reindex(DATES)["mktrf"]

def boot(x, draws=10000, block=12, seed=0):
    rng = np.random.default_rng(seed); T = len(x); nb = int(np.ceil(T / block))
    idx = ((rng.integers(0, T, (draws, nb))[:, :, None] + np.arange(block)).reshape(draws, -1) % T)[:, :T]
    return idx

tab = []
periods = {"1992-2016 (test)": ("1992", "2016"), "2017-2025 (new)": ("2017", "2025"),
           "2017-2019": ("2017", "2019"), "2020-2021": ("2020", "2021"), "2022-2025": ("2022", "2025")}
for name, (a, b) in periods.items():
    sub = F.loc[a:b]
    r = {"period": name, "months": len(sub)}
    for k in F: r[k] = round(sr(sub[k].values), 3)
    r["Market"] = round(sr(mkt.loc[a:b].values.astype(float)), 3)
    tab.append(r)
tab = pd.DataFrame(tab); tab.to_csv(OUT / "tables" / "ensemble_sharpe.csv", index=False)

x = F.loc["2017":"2025"]; idx = boot(np.arange(len(x)))
diffs = []
for a_, b_ in [("ARIMA", "LSTM"), ("ARIMA", "Transformer"), ("LSTM", "Transformer")]:
    d0 = sr(x[a_].values) - sr(x[b_].values)
    db = np.array([sr(x[a_].values[i]) - sr(x[b_].values[i]) for i in idx])
    diffs.append(dict(pair=f"{a_} - {b_}", diff=round(d0, 3), lo=round(2 * d0 - np.quantile(db, .975), 3), hi=round(2 * d0 - np.quantile(db, .025), 3)))
for k in F:
    s0 = sr(x[k].values); sb = np.array([sr(x[k].values[i]) for i in idx])
    diffs.append(dict(pair=f"{k} Sharpe", diff=round(s0, 3), lo=round(2 * s0 - np.quantile(sb, .975), 3), hi=round(2 * s0 - np.quantile(sb, .025), 3)))
diffs = pd.DataFrame(diffs); diffs.to_csv(OUT / "tables" / "post_intervals.csv", index=False)
summ = members.groupby(["model", "split"]).sharpe.agg(["mean", "std"]).round(3)
summ.to_csv(OUT / "tables" / "member_summary.csv")
print(tab.to_string(index=False)); print(diffs.to_string(index=False)); print(summ.to_string())

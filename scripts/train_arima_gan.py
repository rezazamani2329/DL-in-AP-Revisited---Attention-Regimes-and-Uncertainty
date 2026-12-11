"""Train the CPZ GAN with an ARIMA (dynamic factor) macro state, full schedule.

Identical to the full-schedule LSTM/Transformer run (notebook 08) except that both
macro encoders are replaced by fixed ARIMA states (src/models/arima_state.py):
same data, objective, adversary, 256/64/1024 schedule, checkpoint selection on
validation, nine seeds and raw-weight ensemble.

Usage (from the repository root, with the project virtual environment):
    python scripts/train_arima_gan.py            # full run, 9 seeds
    python scripts/train_arima_gan.py --smoke    # 2/1/2 epochs, 1 seed, scratch dir
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))
import transformer_gan_paper as tgp  # noqa: E402
from arima_state import make_gan_factory  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--threads", type=int, default=6)
parser.add_argument("--spec", choices=["arma", "arima", "ar"], default="arima",
                    help="arma: ARMA(p,q) by AIC (first run); arima: same, excluding redundant AR/MA root pairs; ar: AR(p) by BIC")
args = parser.parse_args()

CONFIG = {"seeds": list(range(42, 51)), "epochs": [256, 64, 1024], "learning_rate": 0.001,
    "sdf_hidden": [64, 64], "sdf_macro_dim": 4, "conditional_macro_dim": 32,
    "macro_features": 178, "firm_features": 46, "instruments": 8, "dropout": 0.05,
    "macro_state": "ARIMA(p,0,q) one-step forecasts of training-period principal components, "
                   "p,q<=2 by AIC, parameters fit 1967-1986 only, standardized, tanh",
    "sub_epoch": 4, "ignore_epoch": 64,
    "adversary_selection": "author_training_score_post_update_checkpoint_final_pass",
    "sdf_selection": "highest_validation_raw_sharpe_after_ignore_epoch",
    "stage1_selection": "lowest_validation_unconditional_loss_after_ignore_epoch",
    "sharpe_ddof": 0, "ensemble": "average_raw_weights_then_gross_normalize", "device": "cpu"}
if args.spec == "arima":
    CONFIG["macro_state"] = ("ARIMA(p,0,q) one-step forecasts of training-period principal components, p,q<=2 by AIC, "
                             "excluding fits with nearly cancelling AR and MA roots, parameters fit 1967-1986 only, standardized, tanh")
if args.spec == "ar":
    CONFIG["macro_state"] = ("AR(p) one-step forecasts of training-period principal components, p<=2 by BIC, "
                             "parameters fit 1967-1986 only, standardized, tanh")
if args.smoke:
    CONFIG.update(seeds=[42], epochs=[2, 1, 2], ignore_epoch=0, sub_epoch=1)

DEVICE = torch.device("cpu")
torch.set_num_threads(args.threads)
EXPERIMENT = (Path("/private/tmp/claude-501/s/401726199323/scratchpad") / "arima_smoke") if args.smoke else ROOT / "results" / {"arima": "arima_macro_state", "arma": "arima_unscreened_macro_state", "ar": "ar_macro_state"}[args.spec]
for name in ["models", "tables", "factors"]:
    (EXPERIMENT / name).mkdir(parents=True, exist_ok=True)

DATES = pd.date_range("1967-01-01", "2016-12-01", freq="MS")
LABELS = np.array(["train"] * 240 + ["validation"] * 60 + ["test"] * 300)
DATASETS_ROOT = next(p for p in [ROOT / "datasets", ROOT.parent / "datasets", ROOT.parent / "project " / "datasets"]
                     if (p / "char" / "Char_train.npz").exists())
MACRO_PATH = ROOT / "results" / "macro" / "macro_lstm_input.parquet"

macro_df = pd.read_parquet(MACRO_PATH).sort_values("date").reset_index(drop=True)
macro_cols = [c for c in macro_df.columns if c != "date"]
assert len(macro_cols) == 178
macro_np = macro_df[macro_cols].to_numpy(dtype=np.float32)
macro = torch.tensor(macro_np, device=DEVICE).unsqueeze(0)

filenames = {"train": "Char_train.npz", "validation": "Char_valid.npz", "test": "Char_test.npz"}
panels = {split: tgp.load_panel(DATASETS_ROOT / "char" / filenames[split], DATES[a:b], DEVICE)
          for split, (a, b) in tgp.SPLITS.items()}

# kind='ARIMA' builds the original GAN with fixed ARIMA macro states.
tgp.GAN = make_gan_factory(tgp.GAN, macro_np, spec=args.spec)

fingerprint = tgp.fingerprint_files([MACRO_PATH, *[DATASETS_ROOT / "char" / f for f in filenames.values()],
    ROOT / "src" / "models" / "transformer_gan_paper.py", ROOT / "src" / "models" / "arima_state.py"])
(EXPERIMENT / "manifest.json").write_text(json.dumps({"config": CONFIG, "inputs": fingerprint,
    "torch": torch.__version__, "numpy": np.__version__}, indent=2))

# Causality check: states for the first 300 months must not depend on later data.
from arima_state import build_arima_states  # noqa: E402
z = macro.clone(); z[:, 300:] += 100 * torch.randn_like(z[:, 300:])
for k in (4, 32):
    a, orders = build_arima_states(macro_np, k, spec=args.spec)
    b, _ = build_arima_states(z[0].numpy(), k, spec=args.spec)
    assert np.abs(a[:300] - b[:300]).max() == 0, "ARIMA state uses future data"
    pd.DataFrame({"component": range(k), "order": [str(o) for o in orders]}).to_csv(
        EXPERIMENT / "tables" / f"arima_orders_{k}.csv", index=False)
print("ARIMA state causality check passed.", flush=True)

rows, factors = [], []
score_sums = {split: np.zeros(len(p["r"]), dtype=np.float64) for split, p in panels.items()}
started = time.monotonic()
for seed in CONFIG["seeds"]:
    model, history = tgp.train_member("ARIMA", seed, panels["train"], macro[:, :240], CONFIG,
                                      EXPERIMENT / "models", fingerprint, validation_panels=panels, full_macro=macro)
    factor = tgp.evaluate(model, panels, macro)
    assert factor.shape == (600,) and np.isfinite(factor).all()
    for split, scores in tgp.raw_scores(model, panels, macro).items():
        score_sums[split] += scores
    factors.append(factor)
    for split, (a, b) in tgp.SPLITS.items():
        rows.append({"architecture": "ARIMA", "seed": seed, "split": split, **tgp.stats(factor[a:b])})
    pd.DataFrame({"date": DATES, "split": LABELS, "factor_return": factor}).to_csv(
        EXPERIMENT / "factors" / f"arima_seed_{seed}.csv", index=False)
    print(f"ARIMA seed {seed} done, test monthly SR {tgp.stats(factor[300:])['monthly_sharpe']:.3f}", flush=True)

ensemble = tgp.ensemble_from_raw_scores(score_sums, panels, len(CONFIG["seeds"]))
pd.DataFrame(rows).to_csv(EXPERIMENT / "tables" / "member_performance.csv", index=False)
pd.DataFrame({"date": DATES, "split": LABELS, "gan_arima": ensemble}).to_csv(
    EXPERIMENT / "factors" / "arima_ensemble.csv", index=False)
print("Ensemble monthly SR:", {s: round(float(tgp.stats(ensemble[a:b])["monthly_sharpe"]), 3) for s, (a, b) in tgp.SPLITS.items()})
print(f"Finished in {(time.monotonic() - started) / 60:.1f} minutes.")

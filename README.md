# How Should Deep Learning Read the Economy? ARIMA, LSTM, and Transformers in Asset Pricing

Reza Zamani — University of California, Berkeley, Master of Financial Engineering

This repository contains the code, results and paper draft for a study of the
macroeconomic state inside the deep-learning stochastic discount factor (SDF) of
Chen, Pelger and Zhu (*Deep Learning in Asset Pricing*, Management Science, 2024).

The GAN SDF summarizes 178 macroeconomic series into a low-dimensional state of the
economy. We compare three ways of building that state under identical data,
objective, adversary, training schedule and evaluation:

| Encoder | Idea | Code |
|---|---|---|
| LSTM | recurrence (the original specification) | `src/models/transformer_gan_paper.py` |
| Transformer | causal attention over past months | `src/models/transformer_gan_paper.py` |
| ARIMA | dynamic factor model: principal components + ARIMA one-step forecasts | `src/models/arima_state.py` |

## Main results so far (test period 1992–2016, monthly Sharpe ratio, 9-seed ensembles)

| Model | Train | Validation | Test |
|---|---|---|---|
| Chen, Pelger and Zhu (published) | 2.68 | 1.43 | 0.75 |
| GAN-LSTM, full schedule (replication) | 2.93 | 1.29 | 0.76 |
| GAN-Transformer, full schedule | 3.10 | 1.25 | 0.64 |
| GAN-ARIMA, full schedule | 2.16 | 1.32 | 0.70 |

Pricing of individual stocks (test; loadings averaged over two independent five-network ensembles):
explained variation / cross-sectional R² / weighted cross-sectional R² are 0.080 / 0.038 / 0.229 for ARIMA,
0.069 / 0.034 / 0.210 for the LSTM, 0.062 / 0.034 / 0.207 for the Transformer, and 0.077 / 0.035 / 0.212
for the authors' published SDF.
Test Sharpe differences (12-month block bootstrap, 95%): LSTM − Transformer 0.12 [0.02, 0.23];
LSTM − ARIMA 0.06 [−0.07, 0.23]; ARIMA − Transformer 0.06 [−0.15, 0.27].
Subperiods, regimes and seed dispersion are in `results/time_regime/`; intervals in `results/encoder_comparison/`.
See `results/pricing_metrics/`.

## Layout

```
paper/paper1/        LaTeX draft (main.tex, literature.tex, references.bib)
src/models/          GAN SDF with LSTM / Transformer encoders; ARIMA state encoder
scripts/             pricing metrics, ARIMA training, pipeline helpers
notebooks/           01–012: data preparation, replication, extensions, uncertainty
results/             factors, tables, checkpoints and diagnostics used in the paper
```

## Reproducing

1. Download the authors' data (`Char_train.npz`, `Char_valid.npz`, `Char_test.npz` and the
   macroeconomic series) from Chen, Pelger and Zhu's public release and place the
   characteristic files in `datasets/char/` next to this repository (or in `../datasets/char/`).
   Data files are not redistributed here.
2. `pip install -r requirements.txt` (Python 3.11+, PyTorch).
3. Run notebooks `01`–`07` for data preparation and the replication; `08_full_schedule_comparison`
   for the full-schedule LSTM and Transformer; `python scripts/train_arima_gan.py` for the ARIMA
   encoder; `python scripts/pricing_metrics.py` for explained variation and cross-sectional R².

Checkpoint selection uses the validation period (1987–1991) only; the test period
(1992–2016) is never used for training or model selection.

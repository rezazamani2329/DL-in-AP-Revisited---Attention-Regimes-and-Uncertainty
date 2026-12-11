"""ARIMA (dynamic factor) macro-state encoder for the CPZ GAN.

The LSTM/Transformer encoders map the 178 standardized macro series into a
k-dimensional state h_t (k = 4 for the SDF network, 32 for the adversary).
This module builds the classic econometric counterpart:

1. Principal components: loadings estimated on the training period only
   (1967-1986, first 240 months), applied to every month.
2. ARIMA: for each component an ARIMA(p, 0, q) model, order chosen by AIC over
   p, q in {0, 1, 2}, estimated on the training period only.
3. State: the one-step-ahead forecast E[f_{t+1} | f_1..f_t] from the fixed
   training-period ARIMA parameters, standardized with training moments and
   passed through tanh, the same bounded range as the LSTM/Transformer states.
   The state at month t therefore uses information up to t only, like the
   causal LSTM/Transformer states.

The encoder has no trainable parameters: the macro state is fixed, and the GAN
learns only how to use it. Everything else (SDF network, adversary, objective,
schedule, checkpoint selection) is unchanged from transformer_gan_paper.py.
"""
import itertools
import warnings

import numpy as np
import torch
from torch import nn

TRAIN_MONTHS = 240


def pca_factors(macro, k, train_months=TRAIN_MONTHS):
    """Return (T, k) principal-component scores with training-period loadings."""
    train = macro[:train_months]
    mean = train.mean(0)
    _, _, vt = np.linalg.svd(train - mean, full_matrices=False)
    loadings = vt[:k].T
    # Fix sign so each loading vector has a positive sum (deterministic output).
    loadings *= np.where(loadings.sum(0) < 0, -1.0, 1.0)
    return (macro - mean) @ loadings, loadings


def _redundant(res, tol=0.1):
    """True if an AR root and an MA root (nearly) cancel: a common factor in the ARMA polynomial."""
    ar, ma = np.asarray(res.arparams), np.asarray(res.maparams)
    if len(ar) == 0 or len(ma) == 0:
        return False
    ar_roots = np.roots(np.r_[1.0, -ar])     # inverse roots of 1 - phi(L)
    ma_roots = np.roots(np.r_[1.0, ma])      # inverse roots of 1 + theta(L)
    return bool(np.min(np.abs(ar_roots[:, None] - ma_roots[None, :])) < tol)


def arima_one_step_states(series, train, max_p=2, max_q=2, criterion="aic", drop_redundant=False):
    """One-step-ahead ARIMA forecasts for every month, parameters fit on `train` only.

    `train` is the training-period part of the series, computed on its own so the
    fitted parameters are bit-identical whatever happens later in the sample.
    Returns (states, order) where states[t] = E[x_{t+1} | x_1..x_t].
    """
    from statsmodels.tsa.arima.model import ARIMA

    # Round away ~1e-15 BLAS noise (it depends on memory layout); near-unit-root
    # ARMA likelihoods are flat enough that such noise can move the optimum.
    train = np.round(np.asarray(train, dtype=np.float64), 10)
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
            if p == q == 0:
                continue
            try:
                res = ARIMA(train, order=(p, 0, q), trend="c").fit()
            except Exception:
                continue
            if drop_redundant and _redundant(res):
                continue
            ic = res.aic if criterion == "aic" else res.bic
            if np.isfinite(ic) and (best is None or ic < best[0]):
                best = (ic, (p, 0, q), res)
        _, order, res = best
    # Apply the fixed training parameters to the full series with an explicit
    # causal recursion (regression with ARMA errors around the constant mean):
    #   x_t - mu = sum_i phi_i (x_{t-i} - mu) + e_t + sum_j theta_j e_{t-j}
    # with pre-sample values set to the mean and pre-sample errors to zero.
    # The forecast for t+1 uses x_1..x_t only, by construction.
    mu = float(res.params[0])
    phi = np.asarray(res.arparams, dtype=np.float64)
    theta = np.asarray(res.maparams, dtype=np.float64)
    z = np.asarray(series, dtype=np.float64) - mu
    T = len(z)
    err = np.zeros(T)
    pred = np.zeros(T + 1)          # pred[t] = E[z_t | z_0..z_{t-1}]
    for t in range(T + 1):
        ar = sum(phi[i] * z[t - 1 - i] for i in range(len(phi)) if t - 1 - i >= 0)
        ma = sum(theta[j] * err[t - 1 - j] for j in range(len(theta)) if t - 1 - j >= 0)
        pred[t] = ar + ma
        if t < T:
            err[t] = z[t] - pred[t]
    states = pred[1:] + mu          # states[t] = E[x_{t+1} | x_0..x_t]
    return states, order


def build_arima_states(macro, k, train_months=TRAIN_MONTHS, spec="arma"):
    """(T, k) standardized ARIMA states and the chosen ARIMA orders.

    spec='arma': ARMA(p,q), p,q<=2, by AIC (main specification).
    spec='arima': ARMA(p,q), p,q<=2, by AIC, excluding fits whose AR and MA roots nearly
                 cancel (a redundant common factor; Box and Jenkins).
    spec='ar':   AR(p), p<=2, by BIC (robustness: no MA terms, so no near-cancelling
                 AR/MA roots that turn a white-noise factor into a deterministic cycle).
    """
    macro = np.asarray(macro, dtype=np.float64)
    factors, _ = pca_factors(macro, k, train_months)
    # Training scores computed separately: identical inputs to the ARIMA fit
    # regardless of later data (avoids BLAS round-off differences).
    train_factors, _ = pca_factors(macro[:train_months], k, train_months)
    states, orders = [], []
    for j in range(k):
        if spec == "arima":
            s, order = arima_one_step_states(factors[:, j], train_factors[:, j], drop_redundant=True)
        elif spec == "ar":
            s, order = arima_one_step_states(factors[:, j], train_factors[:, j], max_q=0, criterion="bic")
        else:
            s, order = arima_one_step_states(factors[:, j], train_factors[:, j])
        states.append(s)
        orders.append(order)
    states = np.column_stack(states)
    mu = states[:train_months].mean(0)
    sd = states[:train_months].std(0)
    sd[sd == 0] = 1.0
    # Same bounded output range as the LSTM and Transformer encoders, whose states
    # also pass through tanh. Without it, 2008 values reach 60+ training s.d.
    return np.tanh((states - mu) / sd).astype(np.float32), orders


class ARIMAStateEncoder(nn.Module):
    """Fixed macro-state encoder: returns precomputed ARIMA states for a prefix of months.

    Called exactly like the LSTM/Transformer encoders with x of shape (1, t, 178);
    it returns the states for months 0..t-1, which depend only on data up to each month.
    """

    def __init__(self, states):
        super().__init__()
        self.register_buffer("states", torch.as_tensor(states).unsqueeze(0))

    def forward(self, x):
        return self.states[:, : x.shape[1]].to(x.device)


def make_gan_factory(base_gan_cls, macro_np, spec="arma"):
    """Return a GAN constructor that also accepts kind='ARIMA'.

    For 'LSTM'/'Transformer' it defers to the original class. For 'ARIMA' it builds
    the original model and swaps both macro encoders for fixed ARIMA states
    (4 dims for the SDF, 32 for the adversary).
    """
    cache = {}

    def factory(kind):
        if kind != "ARIMA":
            return base_gan_cls(kind)
        if not cache:
            cache[4], cache["orders4"] = build_arima_states(macro_np, 4, spec=spec)
            cache[32], cache["orders32"] = build_arima_states(macro_np, 32, spec=spec)
        model = base_gan_cls("LSTM")
        model.sdf_macro_encoder = ARIMAStateEncoder(cache[4])
        model.cond_macro_encoder = ARIMAStateEncoder(cache[32])
        model.arima_orders = {"sdf": cache["orders4"], "conditional": cache["orders32"]}
        return model

    return factory

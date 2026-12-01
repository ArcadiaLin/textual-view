"""Metrics, multi-scenario loss, paired entity-cluster bootstrap CIs, and calibration."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

LOSS_SCENARIOS = {
    "balanced": (1.0, 1.0),
    "recall_sensitive": (1.0, 5.0),
    "precision_sensitive": (5.0, 1.0),
}

TOLERANCES = {
    "strict": 0.002,
    "primary": 0.005,
    "relaxed": 0.010,
}


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    n = len(y_t)
    if n == 0:
        return {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "loss": 0.0}
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / n
    loss = (l_fp * fp + l_fn * fn) / n
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "n": n,
        "pos": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "accuracy": acc,
        "fpr": fpr,
        "fnr": fnr,
        "loss": loss,
    }


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    pred_op: np.ndarray,
    pred_base: np.ndarray,
    cost_op: np.ndarray,
    cost_base: np.ndarray,
    cluster_ids: np.ndarray,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
    n_boot: int = 2000,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Paired entity-level cluster bootstrap for ΔLoss and ΔCost."""
    y_t = np.asarray(y_true, dtype=np.int64)
    p_op = np.asarray(pred_op, dtype=np.int64)
    p_bs = np.asarray(pred_base, dtype=np.int64)
    c_op = np.asarray(cost_op, dtype=np.float64)
    c_bs = np.asarray(cost_base, dtype=np.float64)
    cl = np.asarray(cluster_ids)

    loss_op_vec = l_fp * ((y_t == 0) & (p_op == 1)) + l_fn * ((y_t == 1) & (p_op == 0))
    loss_bs_vec = l_fp * ((y_t == 0) & (p_bs == 1)) + l_fn * ((y_t == 1) & (p_bs == 0))
    d_loss_vec = loss_op_vec - loss_bs_vec
    d_cost_vec = c_op - c_bs

    point_d_loss = float(np.mean(d_loss_vec))
    point_d_cost = float(np.mean(d_cost_vec))
    point_cost_ratio = float(np.sum(c_op) / np.sum(c_bs)) if np.sum(c_bs) > 0 else float("nan")

    # Pre-aggregate per cluster for fast vectorized cluster bootstrap
    uniq, inv = np.unique(cl, return_inverse=True)
    k = len(uniq)
    cl_n = np.bincount(inv).astype(np.float64)
    cl_dl = np.bincount(inv, weights=d_loss_vec)
    cl_dc = np.bincount(inv, weights=d_cost_vec)
    cl_cop = np.bincount(inv, weights=c_op)
    cl_cbs = np.bincount(inv, weights=c_bs)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_n = np.sum(cl_n[idx], axis=1)
    boot_dl = np.sum(cl_dl[idx], axis=1) / boot_n
    boot_dc = np.sum(cl_dc[idx], axis=1) / boot_n
    boot_ratio = np.sum(cl_cop[idx], axis=1) / np.maximum(np.sum(cl_cbs[idx], axis=1), 1e-12)

    dl_lo, dl_hi = float(np.percentile(boot_dl, 2.5)), float(np.percentile(boot_dl, 97.5))
    dc_lo, dc_hi = float(np.percentile(boot_dc, 2.5)), float(np.percentile(boot_dc, 97.5))
    r_lo, r_hi = float(np.percentile(boot_ratio, 2.5)), float(np.percentile(boot_ratio, 97.5))

    tol_verdicts = {}
    for tname, eps in TOLERANCES.items():
        if dl_hi <= eps:
            verdict = "PASS_CI"  # 95% CI upper bound <= eps
        elif point_d_loss <= eps:
            verdict = "POINT_ONLY_WIDE_CI"  # point <= eps but CI upper > eps
        else:
            verdict = "FAIL"
        tol_verdicts[tname] = verdict

    return {
        "n_items": int(len(y_t)),
        "n_clusters": int(k),
        "loss_op": float(np.mean(loss_op_vec)),
        "loss_base": float(np.mean(loss_bs_vec)),
        "delta_loss": point_d_loss,
        "delta_loss_ci95": [dl_lo, dl_hi],
        "cost_op_per_item": float(np.mean(c_op)),
        "cost_base_per_item": float(np.mean(c_bs)),
        "delta_cost_per_item": point_d_cost,
        "delta_cost_ci95": [dc_lo, dc_hi],
        "cost_ratio": point_cost_ratio,
        "cost_ratio_ci95": [r_lo, r_hi],
        "tolerance_verdicts": tol_verdicts,
    }


def calibration_metrics(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return {"brier": brier, "ece": float(ece), "logloss": logloss}


def fit_platt_calibrator(p_raw: np.ndarray, y_true: np.ndarray) -> LogisticRegression | None:
    y = np.asarray(y_true, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return None
    p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logit = np.log(p / (1.0 - p)).reshape(-1, 1)
    clf = LogisticRegression(C=1.0, solver="lbfgs")
    clf.fit(logit, y)
    return clf


def apply_platt_calibrator(clf: LogisticRegression | None, p_raw: np.ndarray, default_rate: float = 0.5) -> np.ndarray:
    p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if clf is None:
        return np.full_like(p, default_rate)
    logit = np.log(p / (1.0 - p)).reshape(-1, 1)
    return clf.predict_proba(logit)[:, 1]


def fit_isotonic_calibrator(p_raw: np.ndarray, y_true: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
    iso.fit(np.asarray(p_raw, dtype=np.float64), np.asarray(y_true, dtype=np.float64))
    return iso

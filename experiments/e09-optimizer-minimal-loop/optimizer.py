"""Core offline-replay cost-utility plan selector for E09 (OP-01 minimal loop, strictly D-only)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

CANDIDATE_PREFIX = {
    "B0": "b0",
    "Shared-2B": "s2b",
    "J4_strict": "j4",
}


@dataclass(frozen=True)
class Objective:
    name: str
    R_TP: float
    L_FP: float
    L_FN: float

    @property
    def tau_star(self) -> float:
        """Bayes optimal decision threshold tau* = L_FP / (R_TP + L_FP + L_FN)."""
        denom = self.R_TP + self.L_FP + self.L_FN
        if denom <= 0:
            raise ValueError("R_TP + L_FP + L_FN must be positive")
        return self.L_FP / denom


@dataclass
class CandidateEstimate:
    name: str
    n_pairs: int
    n_edges: int
    k_pos: int
    k_neg: int
    k_tp: int
    k_fp: int
    k_fn: int
    k_tn: int
    pi0_mean: float
    tpr_mean: float
    fpr_mean: float
    u_mean: float
    u_lcb: float
    u_ucb: float
    c_per_pair_mean: float
    c_per_pair_std: float
    c_total_pred: float
    c_total_ucb: float
    u_samples: np.ndarray


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_load_d_only_parquet(
    path: str | Path,
    expected_sha256: str,
    qid: str,
    split_name: str,
    frozen_splits: dict[str, Any],
) -> pd.DataFrame:
    """Load an OP-01 parquet with hard D-only isolation and SHA-256 verification."""
    p = Path(path)
    val_queries = set(frozen_splits.get("val_queries", []))
    dev_queries = set(frozen_splits.get("dev_queries", []))

    if qid in val_queries:
        raise ValueError(f"D-only guard blocked val_query: {qid}")
    if qid not in dev_queries:
        raise ValueError(f"Query {qid} not in frozen dev_queries")
    low_path = str(p).lower()
    if "val_frozen" in low_path or split_name.upper().startswith("V"):
        raise ValueError(f"D-only guard blocked V-split path/name: {p} ({split_name})")

    actual_sha = sha256_file(p)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {p}: expected {expected_sha256}, got {actual_sha}"
        )

    df = pd.read_parquet(p)
    # Also verify no V entities leaked into doc1/doc2
    v_docs = set(frozen_splits["doc_ids"]["products_sf100"]["V"])
    leaked = (set(df["doc1"]).union(set(df["doc2"]))) & v_docs
    if leaked:
        raise ValueError(f"D-only guard detected {len(leaked)} V doc_ids in {p}")
    return df


def extract_candidate_arrays(
    df: pd.DataFrame,
    candidate: str,
    tok_suffix: str,
    calibrator: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_edges [2N], p_edges [2N], tok_pairs [N]) for a candidate."""
    pref = CANDIDATE_PREFIX[candidate]
    y = np.concatenate([df["y12"].to_numpy(dtype=int), df["y21"].to_numpy(dtype=int)])
    p = np.concatenate(
        [df[f"{pref}_p12"].to_numpy(dtype=float), df[f"{pref}_p21"].to_numpy(dtype=float)]
    )
    if calibrator is not None:
        a, b = calibrator
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        p = expit(a * logit(p_clip) + b)
    tok = df[f"{pref}_{tok_suffix}"].to_numpy(dtype=float)
    return y, p, tok


def fit_1d_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit regularized 1D Platt calibration sigma(a * logit(p) + b) on D-fit only."""
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    x = logit(p_clip)
    y_arr = np.asarray(y, dtype=float)
    if len(np.unique(y_arr)) < 2:
        # Degenerate (all 0 or all 1): identity fallback
        return (1.0, 0.0)

    def nll(params: np.ndarray) -> float:
        a, b = params
        z = a * x + b
        # Stable logistic loss + weak L2 regularization toward (1, 0)
        loss = np.mean(np.logaddexp(0.0, z) - y_arr * z)
        reg = 1e-3 * ((a - 1.0) ** 2 + b ** 2)
        return float(loss + reg)

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    a, b = float(res.x[0]), float(res.x[1])
    # Guard against sign flip on tiny noisy slices
    if a <= 0.0:
        return (1.0, 0.0)
    return (a, b)


def exact_utility_from_rates(
    pi0: float | np.ndarray,
    tpr: float | np.ndarray,
    fpr: float | np.ndarray,
    obj: Objective,
) -> float | np.ndarray:
    """Decomposed per-edge expected utility identity:
    U = pi0 * (R_TP * TPR - L_FN * (1 - TPR)) - (1 - pi0) * L_FP * FPR.
    """
    return pi0 * (obj.R_TP * tpr - obj.L_FN * (1.0 - tpr)) - (1.0 - pi0) * obj.L_FP * fpr


def realized_metrics(
    df: pd.DataFrame,
    candidate: str,
    tok_suffix: str,
    obj: Objective,
    calibrator: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Compute exact realized per-edge utility, counts, and logged token cost on a dataframe."""
    y, p, tok = extract_candidate_arrays(df, candidate, tok_suffix, calibrator=calibrator)
    yhat = (p >= obj.tau_star).astype(int)
    tp = int(np.sum((yhat == 1) & (y == 1)))
    fp = int(np.sum((yhat == 1) & (y == 0)))
    fn = int(np.sum((yhat == 0) & (y == 1)))
    tn = int(np.sum((yhat == 0) & (y == 0)))
    n_edges = len(y)
    u_edge = (obj.R_TP * tp - obj.L_FP * fp - obj.L_FN * fn) / n_edges
    pos = tp + fn
    neg = fp + tn
    return {
        "n_pairs": len(df),
        "n_edges": n_edges,
        "pos": pos,
        "pi0": pos / n_edges,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tpr": tp / pos if pos > 0 else float("nan"),
        "fpr": fp / neg if neg > 0 else float("nan"),
        "u_edge": float(u_edge),
        "c_total": float(np.sum(tok)),
        "c_per_pair": float(np.mean(tok)),
    }


def estimate_from_probe(
    probe_df: pd.DataFrame,
    candidates: list[str],
    tok_suffix: str,
    obj: Objective,
    n_target_pairs: int,
    probe_cost_charged: float,
    rng: np.random.Generator,
    mc_samples: int = 2000,
    lcb_alpha: float = 0.10,
    cost_ucb_z: float = 1.2815515655446004,
    calibrators: dict[str, tuple[float, float]] | None = None,
    selectivity_override: float | None = None,
) -> dict[str, CandidateEstimate]:
    """Estimate decomposed posterior (pi0, TPR, FPR, U, C) for all candidates on the same probe."""
    n_p = len(probe_df)
    y_probe = np.concatenate(
        [probe_df["y12"].to_numpy(dtype=int), probe_df["y21"].to_numpy(dtype=int)]
    )
    n_edges = len(y_probe)
    k_pos = int(np.sum(y_probe == 1))
    k_neg = n_edges - k_pos

    # Shared selectivity posterior draws across all candidates (same-sample coupling!)
    if selectivity_override is not None:
        pi0_s = np.full(mc_samples, float(np.clip(selectivity_override, 1e-4, 1.0 - 1e-4)))
        pi0_mean = float(np.clip(selectivity_override, 1e-4, 1.0 - 1e-4))
    else:
        pi0_s = rng.beta(1.0 + k_pos, 1.0 + k_neg, size=mc_samples)
        pi0_mean = (1.0 + k_pos) / (2.0 + n_edges)

    estimates: dict[str, CandidateEstimate] = {}
    for cand in candidates:
        cal = calibrators.get(cand) if calibrators else None
        y, p, tok = extract_candidate_arrays(probe_df, cand, tok_suffix, calibrator=cal)
        yhat = (p >= obj.tau_star).astype(int)
        k_tp = int(np.sum((yhat == 1) & (y == 1)))
        k_fn = int(np.sum((yhat == 0) & (y == 1)))
        k_fp = int(np.sum((yhat == 1) & (y == 0)))
        k_tn = int(np.sum((yhat == 0) & (y == 0)))

        tpr_s = rng.beta(1.0 + k_tp, 1.0 + k_fn, size=mc_samples)
        fpr_s = rng.beta(1.0 + k_fp, 1.0 + k_tn, size=mc_samples)
        u_s = exact_utility_from_rates(pi0_s, tpr_s, fpr_s, obj)

        tpr_mean = (1.0 + k_tp) / (2.0 + k_pos)
        fpr_mean = (1.0 + k_fp) / (2.0 + k_neg)
        u_mean = float(exact_utility_from_rates(pi0_mean, tpr_mean, fpr_mean, obj))
        u_lcb = float(np.quantile(u_s, lcb_alpha))
        u_ucb = float(np.quantile(u_s, 1.0 - lcb_alpha))

        c_mean = float(np.mean(tok))
        c_std = float(np.std(tok, ddof=1)) if n_p > 1 else 0.0
        c_se = c_std / np.sqrt(max(n_p, 1))
        c_total_pred = probe_cost_charged + n_target_pairs * c_mean
        c_total_ucb = probe_cost_charged + n_target_pairs * (c_mean + cost_ucb_z * c_se)

        estimates[cand] = CandidateEstimate(
            name=cand,
            n_pairs=n_p,
            n_edges=n_edges,
            k_pos=k_pos,
            k_neg=k_neg,
            k_tp=k_tp,
            k_fp=k_fp,
            k_fn=k_fn,
            k_tn=k_tn,
            pi0_mean=pi0_mean,
            tpr_mean=tpr_mean,
            fpr_mean=fpr_mean,
            u_mean=u_mean,
            u_lcb=u_lcb,
            u_ucb=u_ucb,
            c_per_pair_mean=c_mean,
            c_per_pair_std=c_std,
            c_total_pred=float(c_total_pred),
            c_total_ucb=float(c_total_ucb),
            u_samples=u_s,
        )
    return estimates


def select_plan_budget(
    estimates: dict[str, CandidateEstimate],
    budget_tokens: float,
    mode: str = "lcb_safe_fallback",
    use_cost_ucb: bool = False,
    lcb_alpha: float = 0.10,
) -> dict[str, Any]:
    """Select plan under budget constraint C(pi) <= B by direct enumeration.

    Modes:
      - 'lcb_direct': argmax_{feasible} u_lcb
      - 'lcb_safe_fallback': per review doc §6.2 step 3; if B0 is feasible,
        only switch away from B0 if a feasible candidate has paired LCB(U(pi) - U(B0)) > 0
        (otherwise fall back to B0). If B0 is infeasible, pick argmax_{feasible} u_lcb.
      - 'point_est': argmax_{feasible} u_mean (no uncertainty bound)
    """
    cost_field = "c_total_ucb" if use_cost_ucb else "c_total_pred"
    feasible = [
        c for c, est in estimates.items() if getattr(est, cost_field) <= budget_tokens + 1e-9
    ]

    if not feasible:
        # Budget infeasible even for cheapest plan: return cheapest as best-effort & flag infeasible
        cheapest = min(estimates.keys(), key=lambda c: getattr(estimates[c], cost_field))
        return {
            "selected": cheapest,
            "pred_feasible": False,
            "feasible_set": [],
            "fell_back_to_b0": False,
        }

    if mode == "point_est":
        chosen = max(feasible, key=lambda c: (estimates[c].u_mean, -estimates[c].c_total_pred))
        return {
            "selected": chosen,
            "pred_feasible": True,
            "feasible_set": feasible,
            "fell_back_to_b0": False,
        }

    if mode == "lcb_direct":
        chosen = max(feasible, key=lambda c: (estimates[c].u_lcb, -estimates[c].c_total_pred))
        return {
            "selected": chosen,
            "pred_feasible": True,
            "feasible_set": feasible,
            "fell_back_to_b0": False,
        }

    if mode == "lcb_safe_fallback":
        if "B0" in feasible:
            b0_s = estimates["B0"].u_samples
            strictly_better = []
            for c in feasible:
                if c == "B0":
                    continue
                diff_lcb = float(np.quantile(estimates[c].u_samples - b0_s, lcb_alpha))
                if diff_lcb > 0.0:
                    strictly_better.append((diff_lcb, estimates[c].u_lcb, c))
            if strictly_better:
                strictly_better.sort(reverse=True)
                chosen = strictly_better[0][2]
                return {
                    "selected": chosen,
                    "pred_feasible": True,
                    "feasible_set": feasible,
                    "fell_back_to_b0": False,
                }
            return {
                "selected": "B0",
                "pred_feasible": True,
                "feasible_set": feasible,
                "fell_back_to_b0": True,
            }
        # B0 itself exceeds budget -> choose max-LCB among budget-feasible plans
        chosen = max(feasible, key=lambda c: (estimates[c].u_lcb, -estimates[c].c_total_pred))
        return {
            "selected": chosen,
            "pred_feasible": True,
            "feasible_set": feasible,
            "fell_back_to_b0": False,
        }

    raise ValueError(f"Unknown selection mode: {mode}")


def select_plan_net_utility(
    estimates: dict[str, CandidateEstimate],
    lam: float,
    cost_scale: float,
    mode: str = "lcb",
) -> str:
    """Comparison selector: maximize U(pi) - lam * C(pi) / cost_scale."""
    if mode == "lcb":
        return max(
            estimates.keys(),
            key=lambda c: estimates[c].u_lcb - lam * (estimates[c].c_total_pred / cost_scale),
        )
    if mode == "point_est":
        return max(
            estimates.keys(),
            key=lambda c: estimates[c].u_mean - lam * (estimates[c].c_total_pred / cost_scale),
        )
    raise ValueError(f"Unknown net-utility mode: {mode}")

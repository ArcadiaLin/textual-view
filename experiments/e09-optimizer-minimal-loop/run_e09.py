"""Reproducible runner for E09: OP-01 minimal cost-utility optimizer loop (strictly D-only).

Outputs are written to runs/e09-optimizer-minimal-loop/ (untracked).
Uses common-random-numbers pairing across selection modes and budget grids for each probe trial.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optimizer import (
    CANDIDATE_PREFIX,
    Objective,
    estimate_from_probe,
    extract_candidate_arrays,
    fit_1d_platt,
    realized_metrics,
    select_plan_budget,
    select_plan_net_utility,
    sha256_file,
    verify_and_load_d_only_parquet,
)

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
OUT_DIR = REPO_ROOT / "runs" / "e09-optimizer-minimal-loop"


def det_seed(base_seed: int, *parts: Any) -> int:
    h = hashlib.sha256(("|".join(str(x) for x in (base_seed, *parts))).encode()).digest()
    return int.from_bytes(h[:8], "big") % (2**32 - 1)


def probe_all_candidates_cost(
    probe_df: pd.DataFrame, candidates: list[str], tok_suffix: str
) -> float:
    return float(
        sum(probe_df[f"{CANDIDATE_PREFIX[c]}_{tok_suffix}"].sum() for c in candidates)
    )


def precompute_pair_arrays(
    df: pd.DataFrame, candidates: list[str], tok_suffix: str, obj: Objective
) -> dict[str, dict[str, np.ndarray]]:
    """Precompute per-pair utility (avg of 2 directed edges) and per-pair token cost for fast replay."""
    y12 = df["y12"].to_numpy(dtype=int)
    y21 = df["y21"].to_numpy(dtype=int)
    out = {}
    for c in candidates:
        pref = CANDIDATE_PREFIX[c]
        p12 = df[f"{pref}_p12"].to_numpy(dtype=float)
        p21 = df[f"{pref}_p21"].to_numpy(dtype=float)
        yh12 = (p12 >= obj.tau_star).astype(int)
        yh21 = (p21 >= obj.tau_star).astype(int)
        u12 = (
            obj.R_TP * ((yh12 == 1) & (y12 == 1))
            - obj.L_FP * ((yh12 == 1) & (y12 == 0))
            - obj.L_FN * ((yh12 == 0) & (y12 == 1))
        )
        u21 = (
            obj.R_TP * ((yh21 == 1) & (y21 == 1))
            - obj.L_FP * ((yh21 == 1) & (y21 == 0))
            - obj.L_FN * ((yh21 == 0) & (y21 == 1))
        )
        out[c] = {
            "u_pair": 0.5 * (u12 + u21),
            "tok_pair": df[f"{pref}_{tok_suffix}"].to_numpy(dtype=float),
        }
    return out


def run_protocol1_disjoint(
    cfg: dict[str, Any],
    probe_pool_df: pd.DataFrame,
    select_df: pd.DataFrame,
    tok_suffix: str,
    tag: str,
    calibrators: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Protocol 1: Entity-disjoint D_train_A (probe pool) -> D_cal (D-select)."""
    cands = cfg["candidates"]
    objs = [Objective(**o) for o in cfg["objectives"]]
    n_trials = int(cfg["n_trials"])
    n_sel = len(select_df)

    real_by_obj: dict[str, dict[str, dict[str, float]]] = {}
    for obj in objs:
        real_by_obj[obj.name] = {
            c: realized_metrics(select_df, c, tok_suffix, obj, calibrator=(calibrators or {}).get(c))
            for c in cands
        }
    c_b0_sel = real_by_obj[objs[0].name]["B0"]["c_total"]

    # 1. Main B2 grid + Net-utility comparison at default_probe_pairs (shared probe draws per trial!)
    n_p_def = int(cfg["default_probe_pairs"])
    b2_rows = []
    net_rows = []
    modes_budget = ["lcb_safe_fallback", "lcb_direct", "point_est"]

    for obj in objs:
        rng = np.random.default_rng(det_seed(cfg["seed"], tag, "b2_main", obj.name))
        # Draw n_trials probe samples & estimates ONCE for this objective
        trial_data = []
        for _ in range(n_trials):
            idx = rng.choice(len(probe_pool_df), size=n_p_def, replace=False)
            p_df = probe_pool_df.iloc[idx]
            p_cost = probe_all_candidates_cost(p_df, cands, tok_suffix)
            est_amort = estimate_from_probe(
                p_df, cands, tok_suffix, obj,
                n_target_pairs=n_sel, probe_cost_charged=0.0,
                rng=rng, mc_samples=cfg["mc_samples"], lcb_alpha=cfg["lcb_alpha"],
                cost_ucb_z=cfg["cost_ucb_z"], calibrators=calibrators,
            )
            # Construct single-query estimate by shifting c_total_pred / c_total_ucb by p_cost
            trial_data.append((p_cost, est_amort))

        for regime, charge_probe, b_fracs in [
            ("amortized_catalog", False, cfg["budget_grid_amortized_frac"]),
            ("single_query_probe_charged", True, cfg["budget_grid_single_query_frac"]),
        ]:
            for b_frac in b_fracs:
                budget_tok = b_frac * c_b0_sel
                for mode in modes_budget:
                    regrets, u_biases, u_abserrs, c_relerrs = [], [], [], []
                    b_sat, pred_feas_cnt, pick_counts = 0, 0, {c: 0 for c in cands}
                    kpos_zero, kpos_lt3, oracle_feas = 0, 0, 0

                    for p_cost, est_base in trial_data:
                        pc = p_cost if charge_probe else 0.0
                        if pc > 0:
                            # Shift predicted cost by probe cost without altering MC samples
                            est = {}
                            for c, e in est_base.items():
                                est[c] = type(e)(
                                    **{**e.__dict__, "c_total_pred": e.c_total_pred + pc, "c_total_ucb": e.c_total_ucb + pc}
                                )
                        else:
                            est = est_base

                        kpos = est["B0"].k_pos
                        if kpos == 0: kpos_zero += 1
                        if kpos < 3: kpos_lt3 += 1

                        sel = select_plan_budget(est, budget_tok, mode=mode, lcb_alpha=cfg["lcb_alpha"])
                        chosen = sel["selected"]
                        pick_counts[chosen] += 1
                        if sel["pred_feasible"]:
                            pred_feas_cnt += 1

                        u_real = real_by_obj[obj.name][chosen]["u_edge"]
                        c_real = pc + real_by_obj[obj.name][chosen]["c_total"]
                        u_pred = est[chosen].u_mean
                        c_pred = est[chosen].c_total_pred

                        u_biases.append(u_pred - u_real)
                        u_abserrs.append(abs(u_pred - u_real))
                        c_relerrs.append((c_pred - c_real) / c_real)
                        if c_real <= budget_tok + 1e-9:
                            b_sat += 1

                        feas_real = [
                            c for c in cands
                            if (pc + real_by_obj[obj.name][c]["c_total"]) <= budget_tok + 1e-9
                        ]
                        if feas_real:
                            oracle_feas += 1
                            best_u = max(real_by_obj[obj.name][c]["u_edge"] for c in feas_real)
                            if c_real <= budget_tok + 1e-9:
                                regrets.append(max(0.0, best_u - u_real))

                    b2_rows.append({
                        "tag": tag,
                        "regime": regime,
                        "objective": obj.name,
                        "budget_frac_b0": b_frac,
                        "mode": mode,
                        "n_probe_pairs": n_p_def,
                        "n_trials": n_trials,
                        "oracle_feasible_rate": round(oracle_feas / n_trials, 4),
                        "pred_feasible_rate": round(pred_feas_cnt / n_trials, 4),
                        "budget_satisfied_rate": round(b_sat / n_trials, 4),
                        "u_bias_mean": round(float(np.mean(u_biases)), 5),
                        "u_mae": round(float(np.mean(u_abserrs)), 5),
                        "c_rel_bias_mean": round(float(np.mean(c_relerrs)), 5),
                        "c_mape": round(float(np.mean(np.abs(c_relerrs))), 5),
                        "regret_mean_feasible": round(float(np.mean(regrets)), 5) if regrets else None,
                        "regret_p95_feasible": round(float(np.quantile(regrets, 0.95)), 5) if regrets else None,
                        "kpos_zero_rate": round(kpos_zero / n_trials, 4),
                        "kpos_lt3_rate": round(kpos_lt3 / n_trials, 4),
                        "pick_counts": pick_counts,
                    })

        # Net-utility comparison on the SAME trial_data
        for lam in cfg["net_utility_lambdas"]:
            best_net = max(
                real_by_obj[obj.name][c]["u_edge"] - lam * (real_by_obj[obj.name][c]["c_total"] / c_b0_sel)
                for c in cands
            )
            for mode in ["lcb", "point_est"]:
                regrets, picks = [], {c: 0 for c in cands}
                for _, est_base in trial_data:
                    chosen = select_plan_net_utility(est_base, lam=lam, cost_scale=c_b0_sel, mode=mode)
                    picks[chosen] += 1
                    net_real = real_by_obj[obj.name][chosen]["u_edge"] - lam * (
                        real_by_obj[obj.name][chosen]["c_total"] / c_b0_sel
                    )
                    regrets.append(max(0.0, best_net - net_real))
                net_rows.append({
                    "tag": tag,
                    "objective": obj.name,
                    "lambda": lam,
                    "mode": mode,
                    "n_probe_pairs": n_p_def,
                    "net_regret_mean": round(float(np.mean(regrets)), 5),
                    "net_regret_p95": round(float(np.quantile(regrets, 0.95)), 5),
                    "pick_counts": picks,
                })

    # 2. B3a: Probe-size sensitivity sweep (share probe draws across regimes & modes!)
    b3a_rows = []
    for n_p in cfg["probe_pair_grid_disjoint"]:
        for obj in objs:
            rng = np.random.default_rng(det_seed(cfg["seed"], tag, "b3a", n_p, obj.name))
            td = []
            for _ in range(n_trials):
                idx = rng.choice(len(probe_pool_df), size=n_p, replace=False) if n_p < len(probe_pool_df) else np.arange(len(probe_pool_df))
                p_df = probe_pool_df.iloc[idx]
                p_cost = probe_all_candidates_cost(p_df, cands, tok_suffix)
                est_base = estimate_from_probe(
                    p_df, cands, tok_suffix, obj,
                    n_target_pairs=n_sel, probe_cost_charged=0.0,
                    rng=rng, mc_samples=cfg["mc_samples"], lcb_alpha=cfg["lcb_alpha"],
                    calibrators=calibrators,
                )
                td.append((p_cost, est_base))

            for regime, charge_probe, b_frac in [
                ("amortized_B1.00", False, 1.00),
                ("amortized_B0.85", False, 0.85),
                ("single_query_B1.00", True, 1.00),
                ("single_query_B1.30", True, 1.30),
            ]:
                budget_tok = b_frac * c_b0_sel
                for mode in ["lcb_safe_fallback", "point_est"]:
                    regrets, u_maes, b_sat, k0, k3 = [], [], 0, 0, 0
                    for p_cost, est_base in td:
                        pc = p_cost if charge_probe else 0.0
                        if pc > 0:
                            est = {
                                c: type(e)(**{**e.__dict__, "c_total_pred": e.c_total_pred + pc, "c_total_ucb": e.c_total_ucb + pc})
                                for c, e in est_base.items()
                            }
                        else:
                            est = est_base
                        if est["B0"].k_pos == 0: k0 += 1
                        if est["B0"].k_pos < 3: k3 += 1
                        sel = select_plan_budget(est, budget_tok, mode=mode, lcb_alpha=cfg["lcb_alpha"])
                        chosen = sel["selected"]
                        u_real = real_by_obj[obj.name][chosen]["u_edge"]
                        c_real = pc + real_by_obj[obj.name][chosen]["c_total"]
                        u_maes.append(abs(est[chosen].u_mean - u_real))
                        if c_real <= budget_tok + 1e-9:
                            b_sat += 1
                        feas_real = [c for c in cands if (pc + real_by_obj[obj.name][c]["c_total"]) <= budget_tok + 1e-9]
                        if feas_real and c_real <= budget_tok + 1e-9:
                            best_u = max(real_by_obj[obj.name][c]["u_edge"] for c in feas_real)
                            regrets.append(max(0.0, best_u - u_real))
                    b3a_rows.append({
                        "tag": tag,
                        "n_probe_pairs": n_p,
                        "regime": regime,
                        "objective": obj.name,
                        "mode": mode,
                        "budget_satisfied_rate": round(b_sat / n_trials, 4),
                        "u_mae": round(float(np.mean(u_maes)), 5),
                        "regret_mean_feasible": round(float(np.mean(regrets)), 5) if regrets else None,
                        "kpos_zero_rate": round(k0 / n_trials, 4),
                        "kpos_lt3_rate": round(k3 / n_trials, 4),
                        "probe_cost_frac_b0": round(float(np.mean([x[0] for x in td]) / c_b0_sel) if charge_probe else 0.0, 4),
                    })

    # 3. B3b: Selectivity estimation error injection
    b3b_rows = []
    pi0_true_sel = real_by_obj[objs[0].name]["B0"]["pi0"]
    for obj in objs:
        budget_tok = 1.20 * c_b0_sel
        best_u_all = max(real_by_obj[obj.name][c]["u_edge"] for c in cands)
        best_cand_all = max(cands, key=lambda c: real_by_obj[obj.name][c]["u_edge"])

        for pert_kind, grid in [("mult", cfg["selectivity_mult_grid"]), ("add", cfg["selectivity_add_grid"])]:
            for val in grid:
                pi0_inj = (
                    float(np.clip(pi0_true_sel * val, 1e-4, 1.0 - 1e-4))
                    if pert_kind == "mult"
                    else float(np.clip(pi0_true_sel + val, 1e-4, 1.0 - 1e-4))
                )
                rng = np.random.default_rng(det_seed(cfg["seed"], tag, "b3b", obj.name, pert_kind, val))
                ests = []
                for _ in range(n_trials):
                    idx = rng.choice(len(probe_pool_df), size=n_p_def, replace=False)
                    p_df = probe_pool_df.iloc[idx]
                    ests.append(
                        estimate_from_probe(
                            p_df, cands, tok_suffix, obj,
                            n_target_pairs=n_sel, probe_cost_charged=0.0,
                            rng=rng, mc_samples=cfg["mc_samples"], lcb_alpha=cfg["lcb_alpha"],
                            calibrators=calibrators, selectivity_override=pi0_inj,
                        )
                    )
                for mode in ["lcb_safe_fallback", "point_est"]:
                    regrets, u_biases, picks = [], [], {c: 0 for c in cands}
                    for est in ests:
                        sel = select_plan_budget(est, budget_tok, mode=mode, lcb_alpha=cfg["lcb_alpha"])
                        chosen = sel["selected"]
                        picks[chosen] += 1
                        u_real = real_by_obj[obj.name][chosen]["u_edge"]
                        u_biases.append(est[chosen].u_mean - u_real)
                        regrets.append(max(0.0, best_u_all - u_real))
                    b3b_rows.append({
                        "tag": tag,
                        "objective": obj.name,
                        "pert_kind": pert_kind,
                        "pert_val": val,
                        "pi0_true": round(pi0_true_sel, 5),
                        "pi0_injected": round(pi0_inj, 5),
                        "mode": mode,
                        "oracle_best_cand": best_cand_all,
                        "u_bias_mean": round(float(np.mean(u_biases)), 5),
                        "regret_mean": round(float(np.mean(regrets)), 5),
                        "regret_p95": round(float(np.quantile(regrets, 0.95)), 5),
                        "pick_counts": picks,
                    })

    return {
        "realized_select": real_by_obj,
        "c_b0_select": c_b0_sel,
        "b2_budget": b2_rows,
        "b2_net_utility": net_rows,
        "b3a_probe_sweep": b3a_rows,
        "b3b_selectivity_injection": b3b_rows,
    }


def run_protocol2_online_reuse(
    cfg: dict[str, Any],
    df: pd.DataFrame,
    tok_suffix: str,
    tag: str,
) -> dict[str, Any]:
    """Protocol 2: Online same-query pair probing + B0 answer reuse on probed pairs (per §6.2 Step 2)."""
    cands = cfg["candidates"]
    objs = [Objective(**o) for o in cfg["objectives"]]
    n_trials = int(cfg["n_trials"])
    n_tot = len(df)
    c_b0_full = float(df[f"b0_{tok_suffix}"].sum())

    full_real = {
        obj.name: {c: realized_metrics(df, c, tok_suffix, obj) for c in cands}
        for obj in objs
    }
    pair_arrs = {obj.name: precompute_pair_arrays(df, cands, tok_suffix, obj) for obj in objs}

    rows = []
    for n_p in cfg["probe_pair_grid_online"]:
        n_rem = n_tot - n_p
        for obj in objs:
            pa = pair_arrs[obj.name]
            rng = np.random.default_rng(det_seed(cfg["seed"], tag, "p2", n_p, obj.name))
            # Draw n_trials splits & estimates ONCE per (n_p, obj)!
            trial_cache = []
            for _ in range(n_trials):
                perm = rng.permutation(n_tot)
                p_idx = perm[:n_p]
                r_idx = perm[n_p:]
                p_df = df.iloc[p_idx]
                p_cost = float(sum(pa[c]["tok_pair"][p_idx].sum() for c in cands))
                est = estimate_from_probe(
                    p_df, cands, tok_suffix, obj,
                    n_target_pairs=n_rem, probe_cost_charged=p_cost,
                    rng=rng, mc_samples=cfg["mc_samples"], lcb_alpha=cfg["lcb_alpha"],
                )
                u_probe_b0 = float(pa["B0"]["u_pair"][p_idx].mean())
                rem_u = {c: float(pa[c]["u_pair"][r_idx].mean()) for c in cands}
                rem_c = {c: float(pa[c]["tok_pair"][r_idx].sum()) for c in cands}
                trial_cache.append((p_cost, est, u_probe_b0, rem_u, rem_c))

            for b_frac in [0.80, 0.90, 1.00, 1.15, 1.30]:
                budget_tok = b_frac * c_b0_full
                no_probe_feas = [
                    full_real[obj.name][c]["u_edge"]
                    for c in cands
                    if full_real[obj.name][c]["c_total"] <= budget_tok + 1e-9
                ]
                best_noprobe = max(no_probe_feas) if no_probe_feas else None

                for mode in ["lcb_safe_fallback", "lcb_direct", "point_est"]:
                    regrets_post, regrets_noprobe, u_biases, c_relerrs = [], [], [], []
                    b_sat, k0, picks = 0, 0, {c: 0 for c in cands}
                    for p_cost, est, u_probe_b0, rem_u, rem_c in trial_cache:
                        if est["B0"].k_pos == 0:
                            k0 += 1
                        sel = select_plan_budget(est, budget_tok, mode=mode, lcb_alpha=cfg["lcb_alpha"])
                        chosen = sel["selected"]
                        picks[chosen] += 1

                        u_real_comb = (n_p * u_probe_b0 + n_rem * rem_u[chosen]) / n_tot
                        c_real_comb = p_cost + rem_c[chosen]
                        u_pred_comb = (n_p * u_probe_b0 + n_rem * est[chosen].u_mean) / n_tot
                        u_biases.append(u_pred_comb - u_real_comb)
                        c_relerrs.append((est[chosen].c_total_pred - c_real_comb) / c_real_comb)
                        if c_real_comb <= budget_tok + 1e-9:
                            b_sat += 1
                            post_feas = [
                                (n_p * u_probe_b0 + n_rem * rem_u[c]) / n_tot
                                for c in cands
                                if p_cost + rem_c[c] <= budget_tok + 1e-9
                            ]
                            if post_feas:
                                regrets_post.append(max(0.0, max(post_feas) - u_real_comb))
                            if best_noprobe is not None:
                                regrets_noprobe.append(best_noprobe - u_real_comb)

                    rows.append({
                        "tag": tag,
                        "n_probe_pairs": n_p,
                        "objective": obj.name,
                        "budget_frac_b0": b_frac,
                        "mode": mode,
                        "budget_satisfied_rate": round(b_sat / n_trials, 4),
                        "u_bias_mean": round(float(np.mean(u_biases)), 5),
                        "u_mae": round(float(np.mean(np.abs(u_biases))), 5),
                        "c_mape": round(float(np.mean(np.abs(c_relerrs))), 5),
                        "regret_postprobe_mean": round(float(np.mean(regrets_post)), 5) if regrets_post else None,
                        "regret_vs_hindsight_noprobe_mean": round(float(np.mean(regrets_noprobe)), 5) if regrets_noprobe else None,
                        "kpos_zero_rate": round(k0 / n_trials, 4),
                        "probe_cost_frac_b0": round(float(np.mean([x[0] for x in trial_cache]) / c_b0_full), 4),
                        "pick_counts": picks,
                    })

    return {"full_realized": full_real, "c_b0_full": c_b0_full, "online_rows": rows}


def run_b4_calibration_transfer(
    cfg: dict[str, Any],
    dfs_tacit: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    """B4 Diagnostic: Within-predicate vs cross-predicate Platt calibration transfer on Tacit-9B (D-only)."""
    cands = cfg["candidates"]
    objs = [Objective(**o) for o in cfg["objectives"]]
    pairs = [
        ("same_pred_Q063", "Q063_D_train_A", "Q063_D_cal"),
        ("same_pred_Q064", "Q064_D_train_A", "Q064_D_cal"),
        ("cross_pred_Q064_to_Q063", "Q064_D_train_A", "Q063_D_cal"),
        ("cross_pred_Q063_to_Q064", "Q063_D_train_A", "Q064_D_cal"),
    ]
    rows = []
    for label, fit_key, eval_key in pairs:
        fit_df = dfs_tacit[fit_key]
        eval_df = dfs_tacit[eval_key]
        cals = {}
        for c in cands:
            y, p, _ = extract_candidate_arrays(fit_df, c, "prompt_tok")
            cals[c] = fit_1d_platt(p, y)
        for obj in objs:
            for c in cands:
                m_raw = realized_metrics(eval_df, c, "prompt_tok", obj, calibrator=None)
                m_cal = realized_metrics(eval_df, c, "prompt_tok", obj, calibrator=cals[c])
                rows.append({
                    "transfer": label,
                    "objective": obj.name,
                    "candidate": c,
                    "platt_a": round(cals[c][0], 4),
                    "platt_b": round(cals[c][1], 4),
                    "u_raw": round(m_raw["u_edge"], 5),
                    "u_cal": round(m_cal["u_edge"], 5),
                    "delta_u_cal_minus_raw": round(m_cal["u_edge"] - m_raw["u_edge"], 5),
                    "tp_fp_fn_raw": f"{m_raw['tp']}/{m_raw['fp']}/{m_raw['fn']}",
                    "tp_fp_fn_cal": f"{m_cal['tp']}/{m_cal['fp']}/{m_cal['fn']}",
                })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    cfg_path = EXP_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg_sha = sha256_file(cfg_path)

    fs_sha = sha256_file(cfg["frozen_splits_path"])
    if fs_sha != cfg["frozen_splits_sha256"]:
        raise RuntimeError(f"frozen_splits SHA mismatch: {fs_sha}")
    frozen_splits = json.loads(Path(cfg["frozen_splits_path"]).read_text())

    dfs: dict[str, dict[str, pd.DataFrame]] = {}
    for mkey, mspec in cfg["inputs"].items():
        dfs[mkey] = {}
        for skey, sspec in mspec["slices"].items():
            dfs[mkey][skey] = verify_and_load_d_only_parquet(
                sspec["path"], sspec["sha256"], sspec["qid"], sspec["split"], frozen_splits
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    p1_tac_q63 = run_protocol1_disjoint(
        cfg, dfs["tacit_9b"]["Q063_D_train_A"], dfs["tacit_9b"]["Q063_D_cal"], "prompt_tok", "tacit_Q063"
    )
    p1_tac_q64 = run_protocol1_disjoint(
        cfg, dfs["tacit_9b"]["Q064_D_train_A"], dfs["tacit_9b"]["Q064_D_cal"], "prompt_tok", "tacit_Q064"
    )

    p2_tac_q63 = run_protocol2_online_reuse(cfg, dfs["tacit_9b"]["Q063_D_cal"], "prompt_tok", "tacit_Q063_Dcal")
    p2_tac_q64 = run_protocol2_online_reuse(cfg, dfs["tacit_9b"]["Q064_D_cal"], "prompt_tok", "tacit_Q064_Dcal")
    p2_gem_q63 = run_protocol2_online_reuse(cfg, dfs["gemini_dm"]["Q063_D_train_A"], "input_tok", "gemini_Q063_DtrainA")
    p2_gem_q64 = run_protocol2_online_reuse(cfg, dfs["gemini_dm"]["Q064_D_cal"], "input_tok", "gemini_Q064_Dcal")

    b4_cal = run_b4_calibration_transfer(cfg, dfs["tacit_9b"])

    summary = {
        "provenance": {
            "experiment_id": cfg["experiment_id"],
            "config_path": str(cfg_path),
            "config_sha256": cfg_sha,
            "frozen_splits_sha256": fs_sha,
            "seed": cfg["seed"],
            "n_trials": cfg["n_trials"],
            "wall_s": round(time.perf_counter() - t0, 3),
            "cost_basis": "offline-replayed logged tokens (NOT live re-measured wall-clock)",
            "cloud_api_calls": 0,
            "v_data_accessed": False,
        },
        "protocol1_disjoint": {
            "tacit_Q063": p1_tac_q63,
            "tacit_Q064": p1_tac_q64,
        },
        "protocol2_online_reuse": {
            "tacit_Q063_Dcal": p2_tac_q63,
            "tacit_Q064_Dcal": p2_tac_q64,
            "gemini_Q063_DtrainA": p2_gem_q63,
            "gemini_Q064_Dcal": p2_gem_q64,
        },
        "b4_calibration_transfer": b4_cal,
    }

    out_json = OUT_DIR / "e09_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"E09 complete in {summary['provenance']['wall_s']}s -> {out_json}")
    print(f"e09_results.json sha256 = {sha256_file(out_json)}")


if __name__ == "__main__":
    main()

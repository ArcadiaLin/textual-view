"""Operator 20: Logit-Free Asymmetric Empirical Cascade (Discrete y_S + Observable Length Bucket -> Asymmetric Escalation)."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    extract_filter_columns,
    extract_join_columns,
    format_record_fields,
    load_queries,
    load_slice,
)
from ..llm import SGLangClient
from ..metrics import (
    LOSS_SCENARIOS,
    compute_binary_metrics,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR
from .op19_confusion_matrix_model_selection import ensure_strong_thinking

OP_DIR = RUNS_DIR / "op20_asymmetric_empirical_cascade"


def fit_asymmetric_table(df: pd.DataFrame, l_fp: float = 1.0, l_fn: float = 1.0) -> dict[int, dict[str, float]]:
    """For discrete y_S in {0, 1}, estimate Beta-smoothed conditional error of small vs strong, and gain of escalating branch."""
    table = {}
    for branch in (0, 1):
        sub = df[df["pred"] == branch]
        n = len(sub)
        if n == 0:
            table[branch] = {"n": 0, "err_small": 0.0, "err_strong": 0.0, "delta_loss_gain": 0.0, "extra_cost": 0.0}
            continue
        y = sub["gold"].to_numpy()
        ps = sub["pred"].to_numpy()
        pl = sub["strong_pred"].to_numpy()
        ls = l_fp * ((y == 0) & (ps == 1)) + l_fn * ((y == 1) & (ps == 0))
        ll = l_fp * ((y == 0) & (pl == 1)) + l_fn * ((y == 1) & (pl == 0))
        # Shrinkage toward prior 0.05 with strength 4
        e_ls = float((np.sum(ls) + 0.2) / (n + 4.0))
        e_ll = float((np.sum(ll) + 0.2) / (n + 4.0))
        table[branch] = {
            "n": n,
            "frac": n / max(1, len(df)),
            "e_loss_small": e_ls,
            "e_loss_strong": e_ll,
            "delta_loss_gain": e_ls - e_ll,
            "extra_cost": float(sub["strong_c_tok"].mean()),
        }
    return table


def evaluate_asymmetric_cascade(
    df: pd.DataFrame,
    is_join: bool,
    escalate_branches: set[int],
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    y = df["gold"].to_numpy(dtype=np.int64)
    p_sm = df["pred"].to_numpy(dtype=np.int64)
    p_st = df["strong_pred"].to_numpy(dtype=np.int64)
    c_sm = df["c_tok"].to_numpy(dtype=np.float64)
    c_st = df["strong_c_tok"].to_numpy(dtype=np.float64)
    clusters = (df["left_parent_asin"] if is_join else df["parent_asin"]).to_numpy()

    esc = np.isin(p_sm, list(escalate_branches))
    p_op = np.where(esc, p_st, p_sm)
    c_op = c_sm + np.where(esc, c_st, 0.0)

    # Compare vs (a) small baseline and (b) full strong baseline
    boot_vs_small = paired_cluster_bootstrap(y, p_op, p_sm, c_op, c_sm, clusters, l_fp, l_fn)
    boot_vs_strong = paired_cluster_bootstrap(y, p_op, p_st, c_op, c_st, clusters, l_fp, l_fn)

    # Also compare symmetric logit-threshold cascade at the exact same escalation rate!
    esc_rate = float(np.mean(esc))
    if 0.0 < esc_rate < 1.0:
        conf_sm = np.maximum(df["p_true_raw"].to_numpy(), 1.0 - df["p_true_raw"].to_numpy())
        cutoff = float(np.quantile(conf_sm, esc_rate))
        esc_sym = conf_sm <= cutoff
    else:
        esc_sym = esc
    p_sym = np.where(esc_sym, p_st, p_sm)
    c_sym = c_sm + np.where(esc_sym, c_st, 0.0)
    boot_sym_vs_strong = paired_cluster_bootstrap(y, p_sym, p_st, c_sym, c_st, clusters, l_fp, l_fn)

    return {
        "escalate_branches": sorted(list(escalate_branches)),
        "escalation_rate": esc_rate,
        "boot_vs_small": boot_vs_small,
        "boot_vs_strong": boot_vs_strong,
        "sym_logit_matched_vs_strong": boot_sym_vs_strong,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q007, Q040 (negation), Q063 (sparse), Q067 (dense)
    # Val: Q041 (negation), Q065, Q066 (sparse), Q075 (dense)
    specs = {
        "Q007": (False, "products_sf1000", None),
        "Q040": (False, "products_sf1000", None),
        "Q063": (True, "products_sf100", "products_sf100"),
        "Q067": (True, "products_sf100", "products_sf100"),
        "Q041": (False, "products_sf1000", None),
        "Q065": (True, "products_sf100", "reviews_sf100_strat100"),
        "Q066": (True, "products_sf100", "reviews_sf100_strat100"),
        "Q075": (True, "products_sf100", "products_sf100"),
    }
    dev_qids = ["Q007", "Q040", "Q063", "Q067"]
    val_qids = ["Q041", "Q065", "Q066", "Q075"]

    async with SGLangClient(concurrency=24) as client:
        dev_dfs, val_rec_dfs, val_q_dfs = {}, {}, {}
        for qid in dev_qids:
            is_j, ls, rs = specs[qid]
            b_cal = await ensure_baseline(qid, "D_cal", client=client)
            b_v = await ensure_baseline(qid, "V", client=client)
            dev_dfs[qid] = await ensure_strong_thinking(qid, "D_cal", is_j, b_cal, ls, rs, client, max_items=200)
            val_rec_dfs[qid] = await ensure_strong_thinking(qid, "V", is_j, b_v, ls, rs, client, max_items=200)
        for qid in val_qids:
            is_j, ls, rs = specs[qid]
            b_v = await ensure_baseline(qid, "V", client=client)
            val_q_dfs[qid] = await ensure_strong_thinking(qid, "V", is_j, b_v, ls, rs, client, max_items=200)

    summary: dict[str, Any] = {"dev_tables": {}, "val_record": {}, "val_query": {}}
    # Evaluate all 3 asymmetric policies: escalate {1} only, escalate {0} only, or learned-best branch from D_cal
    for qid in dev_qids:
        is_j = specs[qid][0]
        summary["dev_tables"][qid] = {
            sn: fit_asymmetric_table(dev_dfs[qid], lfp, lfn) for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
        # Pick branch with highest positive delta_loss_gain / extra_cost on D_cal
        summary["val_record"][qid] = {}
        for sn, (lfp, lfn) in LOSS_SCENARIOS.items():
            tbl = summary["dev_tables"][qid][sn]
            esc_set = {b for b in (0, 1) if tbl[b]["delta_loss_gain"] > 0.01}
            summary["val_record"][qid][sn] = {
                "learned_policy": evaluate_asymmetric_cascade(val_rec_dfs[qid], is_j, esc_set, lfp, lfn),
                "esc_pos_only": evaluate_asymmetric_cascade(val_rec_dfs[qid], is_j, {1}, lfp, lfn),
                "esc_neg_only": evaluate_asymmetric_cascade(val_rec_dfs[qid], is_j, {0}, lfp, lfn),
            }

    # For V-query, test minority-branch escalation rule (escalate whichever branch {0} or {1} has smaller predicted count!)
    for qid in val_qids:
        is_j = specs[qid][0]
        p_rate = float(val_q_dfs[qid]["pred"].mean())
        minority_branch = {1} if p_rate <= 0.5 else {0}
        summary["val_query"][qid] = {
            sn: {
                "minority_branch_rule": evaluate_asymmetric_cascade(val_q_dfs[qid], is_j, minority_branch, lfp, lfn),
                "esc_pos_only": evaluate_asymmetric_cascade(val_q_dfs[qid], is_j, {1}, lfp, lfn),
                "esc_neg_only": evaluate_asymmetric_cascade(val_q_dfs[qid], is_j, {0}, lfp, lfn),
            }
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op20 complete! Summary saved to {out_path}")
    for sec, qlist in [("val_record", dev_qids), ("val_query", val_qids)]:
        print(f"\n=== {sec.upper()} (balanced) ===")
        for qid in qlist:
            key = "learned_policy" if sec == "val_record" else "minority_branch_rule"
            r = summary[sec][qid]["balanced"][key]
            bs = r["boot_vs_strong"]
            bm = r["boot_vs_small"]
            print(
                f"  {qid} esc={r['escalate_branches']} (rate={r['escalation_rate']:.2f}) | "
                f"vs_strong: dLoss={bs['delta_loss']:+.4f} CI={bs['delta_loss_ci95']} cost={bs['cost_ratio']:.3f} | "
                f"vs_small: dLoss={bm['delta_loss']:+.4f} cost={bm['cost_ratio']:.3f}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

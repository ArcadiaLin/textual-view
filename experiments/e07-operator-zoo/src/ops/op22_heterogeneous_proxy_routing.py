"""Operator 22: Heterogeneous Cheap-Proxy Disagreement Routing (Qwen3.5-9B non-thinking + bge-reranker-v2-m3 -> thinking=True)."""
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
from ..reranker import score_bge_reranker
from ..splits import RUNS_DIR
from .op19_confusion_matrix_model_selection import ensure_strong_thinking

OP_DIR = RUNS_DIR / "op22_heterogeneous_proxy_routing"


def score_proxy2_reranker(qid: str, split: str, is_join: bool, df_sub: pd.DataFrame, ls: str, rs: str | None) -> pd.DataFrame:
    cache_path = OP_DIR / f"proxy2_{qid}_{split}_n{len(df_sub)}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    cond = q["filter"]
    df_l = load_slice(ls).set_index("doc_id")
    df_r = load_slice(rs).set_index("doc_id") if rs else None

    pairs = []
    for r in df_sub.itertuples(index=False):
        if is_join:
            _, lc, _, rc = extract_join_columns(q)
            t = f"Left: {format_record_fields(lc, df_l.loc[r.left_doc_id])[:400]}\nRight: {format_record_fields(rc, df_r.loc[r.right_doc_id])[:400]}"
        else:
            cols = extract_filter_columns(q)
            t = format_record_fields(cols, df_l.loc[r.doc_id])[:800]
        pairs.append((cond, t))

    rr = score_bge_reranker(pairs)
    out = pd.DataFrame({
        "rr_logit": rr["logits"],
        "rr_prob": rr["probs"],
        "rr_c_tok": rr["equiv_c_tok_per_item"],
    })
    out.to_parquet(cache_path, index=False)
    return out


def evaluate_hetero_routing(
    df_sub: pd.DataFrame,
    df_p2: pd.DataFrame,
    is_join: bool,
    rr_thresh: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    y = df_sub["gold"].to_numpy(dtype=np.int64)
    y1 = df_sub["pred"].to_numpy(dtype=np.int64)
    y2 = (df_p2["rr_prob"].to_numpy() >= rr_thresh).astype(np.int64)
    p_st = df_sub["strong_pred"].to_numpy(dtype=np.int64)
    c1 = df_sub["c_tok"].to_numpy(dtype=np.float64)
    c2 = df_p2["rr_c_tok"].to_numpy(dtype=np.float64)
    c_st = df_sub["strong_c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_sub["left_parent_asin"] if is_join else df_sub["parent_asin"]).to_numpy()

    # 4 joint cell diagnostics
    cells = {}
    for a in (0, 1):
        for b in (0, 1):
            m = (y1 == a) & (y2 == b)
            n_m = int(np.sum(m))
            cells[f"{a}{b}"] = {
                "n": n_m,
                "gold_pos_rate": float(np.mean(y[m])) if n_m > 0 else None,
                "p1_err_rate": float(np.mean(y1[m] != y[m])) if n_m > 0 else None,
            }

    # Disagreement routing: escalate when y1 != y2
    disagree = (y1 != y2)
    esc_rate = float(np.mean(disagree))
    p_op = np.where(disagree, p_st, y1)
    c_op = c1 + c2 + np.where(disagree, c_st, 0.0)

    # Error coverage: fraction of proxy1's true errors captured by disagreement!
    p1_errs = (y1 != y)
    n_p1_errs = int(np.sum(p1_errs))
    err_cov_disagree = float(np.sum(p1_errs & disagree) / max(1, n_p1_errs)) if n_p1_errs > 0 else None

    # Matched single-proxy confidence cascade (escalate same fraction esc_rate using proxy1's own confidence)
    if 0.0 < esc_rate < 1.0:
        conf1 = np.maximum(df_sub["p_true_raw"].to_numpy(), 1.0 - df_sub["p_true_raw"].to_numpy())
        cut = float(np.quantile(conf1, esc_rate))
        esc_single = conf1 <= cut
    else:
        esc_single = disagree
    err_cov_single = float(np.sum(p1_errs & esc_single) / max(1, n_p1_errs)) if n_p1_errs > 0 else None
    p_single = np.where(esc_single, p_st, y1)
    c_single = c1 + np.where(esc_single, c_st, 0.0)

    return {
        "n_items": len(df_sub),
        "gold_pos": int(y.sum()),
        "n_proxy1_errors": n_p1_errs,
        "escalation_rate": esc_rate,
        "err_coverage_disagree": err_cov_disagree,
        "err_coverage_single_matched": err_cov_single,
        "cells": cells,
        "boot_vs_small": paired_cluster_bootstrap(y, p_op, y1, c_op, c1, clusters, l_fp, l_fn),
        "boot_vs_strong": paired_cluster_bootstrap(y, p_op, p_st, c_op, c_st, clusters, l_fp, l_fn),
        "boot_vs_single_matched": paired_cluster_bootstrap(y, p_op, p_single, c_op, c_single, clusters, l_fp, l_fn),
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q028 (6 pos diagnostic), Q044, Q063
    # Val: Q045, Q034, Q098
    specs = {
        "Q028": (False, "products_sf1000", None),
        "Q044": (False, "products_sf1000", None),
        "Q063": (True, "products_sf100", "products_sf100"),
        "Q045": (False, "products_sf1000", None),
        "Q034": (False, "reviews_sf1000", None),
        "Q098": (True, "products_sf100", "reviews_sf100_strat100"),
    }
    dev_qids = ["Q028", "Q044", "Q063"]
    val_qids = ["Q045", "Q034", "Q098"]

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

    summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}, "val_query": {}}
    for qid in dev_qids:
        is_j, ls, rs = specs[qid]
        p2_cal = score_proxy2_reranker(qid, "D_cal", is_j, dev_dfs[qid], ls, rs)
        p2_v = score_proxy2_reranker(qid, "V", is_j, val_rec_dfs[qid], ls, rs)
        # Choose rr_thresh on D_cal as median or 0.5
        summary["dev_cal"][qid] = evaluate_hetero_routing(dev_dfs[qid], p2_cal, is_j, 0.50)
        summary["val_record"][qid] = evaluate_hetero_routing(val_rec_dfs[qid], p2_v, is_j, 0.50)
    for qid in val_qids:
        is_j, ls, rs = specs[qid]
        p2_v = score_proxy2_reranker(qid, "V", is_j, val_q_dfs[qid], ls, rs)
        summary["val_query"][qid] = evaluate_hetero_routing(val_q_dfs[qid], p2_v, is_j, 0.50)

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op22 complete! Summary saved to {out_path}")
    for sec in ["dev_cal", "val_record", "val_query"]:
        print(f"\n=== {sec.upper()} ===")
        for qid, r in summary[sec].items():
            bs = r["boot_vs_strong"]
            bm = r["boot_vs_single_matched"]
            print(
                f"  {qid} (pos={r['gold_pos']}, p1_err={r['n_proxy1_errors']}): esc={r['escalation_rate']:.2f} "
                f"err_cov_disagree={r['err_coverage_disagree']} vs single={r['err_coverage_single_matched']} | "
                f"vs_strong: dLoss={bs['delta_loss']:+.4f} cost={bs['cost_ratio']:.3f} | "
                f"vs_single: dLoss={bm['delta_loss']:+.4f}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

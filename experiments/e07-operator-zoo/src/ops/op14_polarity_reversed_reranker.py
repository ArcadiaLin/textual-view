"""Operator 14: Polarity-Reversed One-Sided Risk-Controlled Reranker Prefilter (bge-reranker-v2-m3)."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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
    apply_platt_calibrator,
    calibration_metrics,
    fit_platt_calibrator,
    paired_cluster_bootstrap,
)
from ..reranker import score_bge_reranker
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op14_polarity_reversed_reranker"

# Explicit existential dual queries P_dual such that P_dual => NOT P under the exact same evidence rules
DUAL_QUERIES: dict[str, str] = {
    "Q002": "The product properties explicitly mention the product's dimensions (length, width, height, or size).",
    "Q007": "The product description explicitly says who the product is intended for (target user, audience, or profession).",
    "Q040": "The product description clearly says who the product is intended for (target user, audience, or profession).",
    "Q041": "The product details provide a clear warranty duration or coverage period.",
    "Q067": "The two product descriptions appear to describe the exact same product.",
}


def _build_docs_for_rerank(qid: str, is_join: bool, df_base: pd.DataFrame, left_slice: str, right_slice: str | None) -> list[str]:
    q = load_queries()[qid]
    df_l = load_slice(left_slice).set_index("doc_id")
    df_r = load_slice(right_slice).set_index("doc_id") if right_slice else None
    docs = []
    if not is_join:
        cols = extract_filter_columns(q)
        for r in df_base.itertuples(index=False):
            docs.append(format_record_fields(cols, df_l.loc[r.doc_id]))
    else:
        _, l_c, _, r_c = extract_join_columns(q)
        for r in df_base.itertuples(index=False):
            t1 = format_record_fields(l_c, df_l.loc[r.left_doc_id])
            t2 = format_record_fields(r_c, df_r.loc[r.right_doc_id])
            docs.append(f"Product 1:\n{t1[:600]}\n\nProduct 2:\n{t2[:600]}")
    return docs


def score_orig_and_dual(qid: str, split: str, is_join: bool, df_base: pd.DataFrame, ls: str, rs: str | None) -> pd.DataFrame:
    cache_path = OP_DIR / f"rerank_{qid}_{split}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    orig_q = q["filter"]
    dual_q = DUAL_QUERIES[qid]
    docs = _build_docs_for_rerank(qid, is_join, df_base, ls, rs)

    r_orig = score_bge_reranker([(orig_q, d) for d in docs])
    r_dual = score_bge_reranker([(dual_q, d) for d in docs])
    out = pd.DataFrame({
        "orig_logit": r_orig["logits"],
        "orig_prob": r_orig["probs"],
        "orig_c_tok": r_orig["equiv_c_tok_per_item"],
        "dual_logit": r_dual["logits"],
        "dual_prob": r_dual["probs"],
        "dual_c_tok": r_dual["equiv_c_tok_per_item"],
    })
    out.to_parquet(cache_path, index=False)
    return out


def evaluate_one_sided_reject(
    df_base: pd.DataFrame,
    df_rr: pd.DataFrame,
    is_join: bool,
    cal_dual: Any,
    rate_neg: float,
    tau_rej: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_base["left_parent_asin"] if is_join else df_base["parent_asin"]).to_numpy()

    # Calibrated P(gold == 0 | dual_prob)
    p_neg_cal = apply_platt_calibrator(cal_dual, df_rr["dual_prob"].to_numpy(), default_rate=rate_neg)
    early_rej = p_neg_cal >= tau_rej
    p_op = np.where(early_rej, 0, p_base)
    c_op = df_rr["dual_c_tok"].to_numpy() + np.where(early_rej, 0.0, c_base)

    n_rej = int(np.sum(early_rej))
    fn_rej = int(np.sum(early_rej & (y_true == 1)))
    y_neg = (y_true == 0).astype(np.int64)
    auc_dual = float(roc_auc_score(y_neg, df_rr["dual_logit"])) if len(np.unique(y_neg)) == 2 else None
    auc_orig = float(roc_auc_score(y_true, df_rr["orig_logit"])) if len(np.unique(y_true)) == 2 else None

    boot = paired_cluster_bootstrap(y_true, p_op, p_base, c_op, c_base, clusters, l_fp, l_fn)
    return {
        "tau_rej": tau_rej,
        "auc_orig_on_P": auc_orig,
        "auc_dual_on_notP": auc_dual,
        "reject_rate": n_rej / max(1, len(df_base)),
        "fn_in_rejected": fn_rej,
        "cond_fn_rate_in_rejected": fn_rej / n_rej if n_rej > 0 else 0.0,
        "cal_dual_platt": calibration_metrics(y_neg, p_neg_cal),
        "boot": boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q002, Q007, Q040 (Filter), Q067 (Join p x p)
    # Val: Q041 (Filter V-query), Q067 (V-record)
    specs = {
        "Q002": (False, "products_sf1000", None),
        "Q007": (False, "products_sf1000", None),
        "Q040": (False, "products_sf1000", None),
        "Q067": (True, "products_sf100", "products_sf100"),
        "Q041": (False, "products_sf1000", None),
    }
    dev_qids = ["Q002", "Q007", "Q040", "Q067"]
    val_qids = ["Q041"]

    async with SGLangClient(concurrency=32) as client:
        baselines = {}
        for qid in dev_qids:
            for sp in ["D_train", "D_cal", "V"]:
                baselines[(qid, sp)] = await ensure_baseline(qid, sp, client=client)
        for qid in val_qids:
            baselines[(qid, "V")] = await ensure_baseline(qid, "V", client=client)

    rr = {}
    for qid in dev_qids:
        is_j, ls, rs = specs[qid]
        for sp in ["D_train", "D_cal", "V"]:
            rr[(qid, sp)] = score_orig_and_dual(qid, sp, is_j, baselines[(qid, sp)], ls, rs)
    for qid in val_qids:
        is_j, ls, rs = specs[qid]
        rr[(qid, "V")] = score_orig_and_dual(qid, "V", is_j, baselines[(qid, "V")], ls, rs)

    per_q_cal = {}
    pool_p, pool_y = [], []
    for qid in dev_qids:
        dp = rr[(qid, "D_train")]["dual_prob"].to_numpy()
        yn = (baselines[(qid, "D_train")]["gold"].to_numpy() == 0).astype(np.int64)
        per_q_cal[qid] = (fit_platt_calibrator(dp, yn), float(np.mean(yn)))
        if qid != "Q067":
            pool_p.append(dp); pool_y.append(yn)
    pool_cal = fit_platt_calibrator(np.concatenate(pool_p), np.concatenate(pool_y))
    pool_rate = float(np.mean(np.concatenate(pool_y)))

    taus = [0.70, 0.85, 0.95, 0.99]
    summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}, "val_query": {}}
    for qid in dev_qids:
        is_j = specs[qid][0]
        cal, rate = per_q_cal[qid]
        summary["dev_cal"][qid] = {
            sn: [evaluate_one_sided_reject(baselines[(qid, "D_cal")], rr[(qid, "D_cal")], is_j, cal, rate, t, lfp, lfn) for t in taus]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
        summary["val_record"][qid] = {
            sn: [evaluate_one_sided_reject(baselines[(qid, "V")], rr[(qid, "V")], is_j, cal, rate, t, lfp, lfn) for t in [0.85, 0.95, 0.99]]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
    for qid in val_qids:
        is_j = specs[qid][0]
        summary["val_query"][qid] = {
            sn: [evaluate_one_sided_reject(baselines[(qid, "V")], rr[(qid, "V")], is_j, pool_cal, pool_rate, t, lfp, lfn) for t in [0.85, 0.95, 0.99]]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op14 complete! Summary saved to {out_path}")
    for sec, qlist in [("dev_cal", dev_qids), ("val_record", dev_qids), ("val_query", val_qids)]:
        for qid in qlist:
            print(f"\n=== {sec.upper()} {qid} (balanced) ===")
            for g in summary[sec][qid]["balanced"]:
                b = g["boot"]
                print(
                    f"  tau={g['tau_rej']:.2f} auc_orig={g['auc_orig_on_P']} auc_dual={g['auc_dual_on_notP']} "
                    f"rej={g['reject_rate']:.3f} FN_rej={g['fn_in_rejected']} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost={b['cost_ratio']:.3f}"
                )


if __name__ == "__main__":
    asyncio.run(run_all())

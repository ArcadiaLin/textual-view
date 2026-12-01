"""Operator 7: Witness & Refutation Dual-Branch noul Operator (Shared Input -> (p+, p-) -> 4-region calibrated decision)."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    extract_filter_columns,
    extract_join_columns,
    format_record_fields,
    load_queries,
    load_slice,
)
from ..llm import SGLangClient, extract_label_probs_from_logprobs
from ..metrics import (
    LOSS_SCENARIOS,
    calibration_metrics,
    compute_binary_metrics,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op07_dual_evidence_noul"


async def run_dual_branches(
    qid: str,
    split: str,
    is_join: bool,
    df_base: pd.DataFrame,
    left_slice: str,
    right_slice: str | None,
    client: SGLangClient,
) -> pd.DataFrame:
    cache_path = OP_DIR / f"dual_{qid}_{split}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    df_l = load_slice(left_slice).set_index("doc_id")
    df_r = load_slice(right_slice).set_index("doc_id") if right_slice else None

    pos_msgs, neg_msgs = [], []
    sys_p = SYSTEM_PROMPT_JOIN if is_join else SYSTEM_PROMPT_FILTER
    for r in df_base.itertuples(index=False):
        if is_join:
            l_a, l_c, r_a, r_c = extract_join_columns(q)
            shared = (
                f"[Condition]\n{cond}\n\n"
                f"[Left Record ({l_a})]\n{format_record_fields(l_c, df_l.loc[r.left_doc_id], prefix=f'{l_a}.')}\n\n"
                f"[Right Record ({r_a})]\n{format_record_fields(r_c, df_r.loc[r.right_doc_id], prefix=f'{r_a}.')}\n\n"
            )
        else:
            cols = extract_filter_columns(q)
            shared = (
                f"[Condition]\n{cond}\n\n"
                f"[Record Fields]\n{format_record_fields(cols, df_l.loc[r.doc_id])}\n\n"
            )

        p_pos = (
            shared
            + "[Evidence Question E+]\nIs there EXPLICIT POSITIVE EVIDENCE in the fields supporting that [Condition] holds?\n"
            "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        p_neg = (
            shared
            + "[Evidence Question E-]\nIs there EXPLICIT CONTRADICTING/REFUTING EVIDENCE in the fields proving that [Condition] does NOT hold?\n"
            "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        pos_msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": p_pos}])
        neg_msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": p_neg}])

    r_pos, _ = await client.chat_batch(pos_msgs, max_tokens=16, temperature=0.0, enable_thinking=False)
    r_neg, _ = await client.chat_batch(neg_msgs, max_tokens=16, temperature=0.0, enable_thinking=False)

    rows = []
    for idx, (rp, rn) in enumerate(zip(r_pos, r_neg)):
        pp, mp, _ = extract_label_probs_from_logprobs(rp.logprobs_content, ["TRUE", "FALSE"], "<answer>")
        pn, mn, _ = extract_label_probs_from_logprobs(rn.logprobs_content, ["TRUE", "FALSE"], "<answer>")
        rows.append({
            "row_idx": idx,
            "p_pos": pp["TRUE"] if mp > 0 else 0.5,
            "p_neg": pn["TRUE"] if mn > 0 else 0.5,
            "c_tok_pos": rp.c_tok,
            "c_tok_neg": rn.c_tok,
            "c_tok_total": rp.c_tok + rn.c_tok,
            "cached_ratio_neg": rn.cached_tokens / max(1, rn.prompt_tokens),
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    return out_df


def _features(df_dual: pd.DataFrame) -> np.ndarray:
    pp = np.clip(df_dual["p_pos"].to_numpy(), 1e-5, 1.0 - 1e-5)
    pn = np.clip(df_dual["p_neg"].to_numpy(), 1e-5, 1.0 - 1e-5)
    lp = np.log(pp / (1.0 - pp))
    ln = np.log(pn / (1.0 - pn))
    # Interaction term captures conflict (both high) and missing (both low)
    return np.column_stack([lp, ln, pp * pn, (1.0 - pp) * (1.0 - pn)])


def evaluate_dual(
    df_base: pd.DataFrame,
    df_dual: pd.DataFrame,
    is_join: bool,
    clf: LogisticRegression,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_base["left_parent_asin"] if is_join else df_base["parent_asin"]).to_numpy()

    X = _features(df_dual)
    p_hat = clf.predict_proba(X)[:, 1]
    thresh = l_fp / (l_fp + l_fn)
    pred_op = (p_hat >= thresh).astype(np.int64)
    c_op = df_dual["c_tok_total"].to_numpy()

    # 4-region diagnostic
    pp = df_dual["p_pos"].to_numpy() >= 0.5
    pn = df_dual["p_neg"].to_numpy() >= 0.5
    regions = {}
    for name, mask in [
        ("support_only", pp & (~pn)),
        ("refute_only", (~pp) & pn),
        ("missing_both_low", (~pp) & (~pn)),
        ("conflict_both_high", pp & pn),
    ]:
        n_r = int(np.sum(mask))
        regions[name] = {
            "n": n_r,
            "gold_pos_rate": float(np.mean(y_true[mask])) if n_r > 0 else None,
            "base_err_rate": float(np.mean(y_true[mask] != p_base[mask])) if n_r > 0 else None,
        }

    boot = paired_cluster_bootstrap(y_true, pred_op, p_base, c_op, c_base, clusters, l_fp, l_fn)
    return {
        "regions": regions,
        "cached_ratio_neg_mean": float(df_dual["cached_ratio_neg"].mean()),
        "cal_dual": calibration_metrics(y_true, p_hat),
        "cal_base_raw": calibration_metrics(y_true, df_base["p_true_raw"].to_numpy()),
        "metrics_op": compute_binary_metrics(y_true, pred_op, l_fp, l_fn),
        "metrics_base": compute_binary_metrics(y_true, p_base, l_fp, l_fn),
        "boot": boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q044 (Filter products), Q071 (Join p x r)
    # Val: Q034 (Filter reviews), Q098 (Join p x r)
    specs = {
        "Q044": (False, "products_sf1000", None),
        "Q071": (True, "products_sf100", "reviews_sf100_strat100"),
        "Q034": (False, "reviews_sf1000", None),
        "Q098": (True, "products_sf100", "reviews_sf100_strat100"),
    }
    dev_qids = ["Q044", "Q071"]
    val_qids = ["Q034", "Q098"]

    async with SGLangClient(concurrency=32) as client:
        baselines, duals = {}, {}
        for qid in dev_qids:
            is_j, ls, rs = specs[qid]
            for sp in ["D_train", "D_cal", "V"]:
                baselines[(qid, sp)] = await ensure_baseline(qid, sp, client=client)
                duals[(qid, sp)] = await run_dual_branches(qid, sp, is_j, baselines[(qid, sp)], ls, rs, client)
        for qid in val_qids:
            is_j, ls, rs = specs[qid]
            baselines[(qid, "V")] = await ensure_baseline(qid, "V", client=client)
            duals[(qid, "V")] = await run_dual_branches(qid, "V", is_j, baselines[(qid, "V")], ls, rs, client)

    # Fit per-query and pooled logistic calibrator on D_train
    per_q_clf = {}
    X_pool, y_pool = [], []
    for qid in dev_qids:
        X_tr = _features(duals[(qid, "D_train")])
        y_tr = baselines[(qid, "D_train")]["gold"].to_numpy(dtype=np.int64)
        clf = LogisticRegression(C=1.0).fit(X_tr, y_tr)
        per_q_clf[qid] = clf
        X_pool.append(X_tr); y_pool.append(y_tr)
    pool_clf = LogisticRegression(C=1.0).fit(np.vstack(X_pool), np.concatenate(y_pool))

    summary: dict[str, Any] = {"dev": {}, "val_record": {}, "val_query": {}}
    for qid in dev_qids:
        is_j = specs[qid][0]
        summary["dev"][qid] = {
            sn: evaluate_dual(baselines[(qid, "D_cal")], duals[(qid, "D_cal")], is_j, per_q_clf[qid], lfp, lfn)
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
        summary["val_record"][qid] = {
            sn: evaluate_dual(baselines[(qid, "V")], duals[(qid, "V")], is_j, per_q_clf[qid], lfp, lfn)
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
    for qid in val_qids:
        is_j = specs[qid][0]
        summary["val_query"][qid] = {
            sn: evaluate_dual(baselines[(qid, "V")], duals[(qid, "V")], is_j, pool_clf, lfp, lfn)
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op07 complete! Summary saved to {out_path}")
    for sec, qlist in [("dev", dev_qids), ("val_record", dev_qids), ("val_query", val_qids)]:
        for qid in qlist:
            print(f"\n=== {sec.upper()} {qid} ===")
            for sn in ["balanced", "recall_sensitive", "precision_sensitive"]:
                g = summary[sec][qid][sn]
                b = g["boot"]
                print(
                    f"  {sn:19s} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} "
                    f"cost_ratio={b['cost_ratio']:.3f} cache_hit={g['cached_ratio_neg_mean']:.2f}"
                )


if __name__ == "__main__":
    asyncio.run(run_all())

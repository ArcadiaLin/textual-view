"""Operator 19: Empirical Confusion-Matrix-Driven Model Selection (Qwen3.5-9B non-thinking vs thinking=True)."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    build_filter_prompt,
    build_join_prompt,
    load_queries,
    load_slice,
    parse_verdict,
)
from ..llm import SGLangClient
from ..metrics import (
    LOSS_SCENARIOS,
    compute_binary_metrics,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op19_confusion_matrix_model_selection"


async def ensure_strong_thinking(
    qid: str,
    split: str,
    is_join: bool,
    df_base: pd.DataFrame,
    left_slice: str,
    right_slice: str | None,
    client: SGLangClient,
    max_items: int = 250,
) -> pd.DataFrame:
    cache_path = OP_DIR / f"strong_think_{qid}_{split}_n{max_items}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    sub = df_base.iloc[: min(max_items, len(df_base))].copy().reset_index(drop=True)
    q = load_queries()[qid]
    df_l = load_slice(left_slice).set_index("doc_id")
    df_r = load_slice(right_slice).set_index("doc_id") if right_slice else None

    msgs = []
    for r in sub.itertuples(index=False):
        if is_join:
            p = build_join_prompt(q, df_l.loc[r.left_doc_id], df_r.loc[r.right_doc_id])
            msgs.append([{"role": "system", "content": SYSTEM_PROMPT_JOIN}, {"role": "user", "content": p}])
        else:
            p = build_filter_prompt(q, df_l.loc[r.doc_id])
            msgs.append([{"role": "system", "content": SYSTEM_PROMPT_FILTER}, {"role": "user", "content": p}])

    resps, wall_s = await client.chat_batch(msgs, max_tokens=1024, temperature=0.0, enable_thinking=True, logprobs=False)
    rows = []
    for idx, resp in enumerate(resps):
        pred = parse_verdict(resp.content)
        rows.append({
            "strong_pred": int(pred) if pred is not None else int(sub.iloc[idx]["pred"]),
            "strong_parse_ok": pred is not None,
            "strong_c_tok": resp.c_tok,
            "strong_completion_tokens": resp.completion_tokens,
        })
    out_df = pd.concat([sub, pd.DataFrame(rows)], axis=1)
    out_df.to_parquet(cache_path, index=False)
    return out_df


def empirical_profile(df: pd.DataFrame, pred_col: str, cost_col: str) -> dict[str, float]:
    """Beta(1,1) posterior mean estimates of pi0, FPR, FNR, and mean cost."""
    y = df["gold"].to_numpy(dtype=np.int64)
    p = df[pred_col].to_numpy(dtype=np.int64)
    n = len(y)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    return {
        "n": n,
        "pi0_hat": (pos + 1.0) / (n + 2.0),
        "fpr_hat": (fp + 1.0) / (neg + 2.0),
        "fnr_hat": (fn + 1.0) / (pos + 2.0),
        "mean_c_tok": float(df[cost_col].mean()),
    }


def expected_objective(prof: dict[str, float], l_fp: float, l_fn: float, lam: float) -> float:
    pi0 = prof["pi0_hat"]
    e_loss = l_fp * (1.0 - pi0) * prof["fpr_hat"] + l_fn * pi0 * prof["fnr_hat"]
    return e_loss + lam * prof["mean_c_tok"]


def eval_selector_on_queries(
    eval_dfs: dict[str, pd.DataFrame],
    profiles_small: dict[str, dict[str, float]],
    profiles_strong: dict[str, dict[str, float]],
    lam_grid: list[float],
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> list[dict[str, Any]]:
    rows = []
    for lam in lam_grid:
        sel_loss_sum = 0.0
        sel_cost_sum = 0.0
        sm_loss_sum = 0.0
        sm_cost_sum = 0.0
        st_loss_sum = 0.0
        st_cost_sum = 0.0
        n_tot = 0
        choices = {}
        for qid, df in eval_dfs.items():
            obj_sm = expected_objective(profiles_small[qid], l_fp, l_fn, lam)
            obj_st = expected_objective(profiles_strong[qid], l_fp, l_fn, lam)
            pick = "strong" if obj_st < obj_sm else "small"
            choices[qid] = pick

            y = df["gold"].to_numpy()
            p_sm = df["pred"].to_numpy()
            p_st = df["strong_pred"].to_numpy()
            c_sm = df["c_tok"].to_numpy()
            c_st = df["strong_c_tok"].to_numpy()

            l_sm = l_fp * ((y == 0) & (p_sm == 1)) + l_fn * ((y == 1) & (p_sm == 0))
            l_st = l_fp * ((y == 0) & (p_st == 1)) + l_fn * ((y == 1) & (p_st == 0))

            sm_loss_sum += float(np.sum(l_sm)); sm_cost_sum += float(np.sum(c_sm))
            st_loss_sum += float(np.sum(l_st)); st_cost_sum += float(np.sum(c_st))
            if pick == "strong":
                sel_loss_sum += float(np.sum(l_st)); sel_cost_sum += float(np.sum(c_st))
            else:
                sel_loss_sum += float(np.sum(l_sm)); sel_cost_sum += float(np.sum(c_sm))
            n_tot += len(df)

        rows.append({
            "lambda": lam,
            "choices": choices,
            "n_strong_picked": sum(1 for v in choices.values() if v == "strong"),
            "sel_obj": (sel_loss_sum + lam * sel_cost_sum) / n_tot,
            "small_obj": (sm_loss_sum + lam * sm_cost_sum) / n_tot,
            "strong_obj": (st_loss_sum + lam * st_cost_sum) / n_tot,
            "sel_loss": sel_loss_sum / n_tot,
            "small_loss": sm_loss_sum / n_tot,
            "strong_loss": st_loss_sum / n_tot,
            "sel_cost": sel_cost_sum / n_tot,
            "small_cost": sm_cost_sum / n_tot,
            "strong_cost": st_cost_sum / n_tot,
        })
    return rows


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q000, Q010, Q044 (Filter), Q063, Q064 (Join)
    # Val: Q034 (Filter rev), Q036, Q045 (Filter prod), Q065 (Join p x r), Q081 (Join p x p)
    specs = {
        "Q000": (False, "products_sf1000", None),
        "Q010": (False, "products_sf1000", None),
        "Q044": (False, "products_sf1000", None),
        "Q063": (True, "products_sf100", "products_sf100"),
        "Q064": (True, "products_sf100", "products_sf100"),
        "Q034": (False, "reviews_sf1000", None),
        "Q036": (False, "products_sf1000", None),
        "Q045": (False, "products_sf1000", None),
        "Q065": (True, "products_sf100", "reviews_sf100_strat100"),
        "Q081": (True, "products_sf100", "products_sf100"),
    }
    dev_qids = ["Q000", "Q010", "Q044", "Q063", "Q064"]
    val_qids = ["Q034", "Q036", "Q045", "Q065", "Q081"]

    async with SGLangClient(concurrency=24) as client:
        dev_cal_dfs, val_rec_dfs, val_q_dfs = {}, {}, {}
        for qid in dev_qids:
            is_j, ls, rs = specs[qid]
            b_cal = await ensure_baseline(qid, "D_cal", client=client)
            b_v = await ensure_baseline(qid, "V", client=client)
            dev_cal_dfs[qid] = await ensure_strong_thinking(qid, "D_cal", is_j, b_cal, ls, rs, client, max_items=200)
            val_rec_dfs[qid] = await ensure_strong_thinking(qid, "V", is_j, b_v, ls, rs, client, max_items=200)
        for qid in val_qids:
            is_j, ls, rs = specs[qid]
            b_v = await ensure_baseline(qid, "V", client=client)
            val_q_dfs[qid] = await ensure_strong_thinking(qid, "V", is_j, b_v, ls, rs, client, max_items=200)

    # Fit per-query empirical profiles on D_cal, test on V-record (same predicate, new records)
    prof_sm_dev = {q: empirical_profile(dev_cal_dfs[q], "pred", "c_tok") for q in dev_qids}
    prof_st_dev = {q: empirical_profile(dev_cal_dfs[q], "strong_pred", "strong_c_tok") for q in dev_qids}

    # For V-query (unseen predicate), use pooled offline meta-profile by task type (Filter vs Join) from dev_cal
    f_df = pd.concat([dev_cal_dfs[q] for q in ["Q000", "Q010", "Q044"]], ignore_index=True)
    j_df = pd.concat([dev_cal_dfs[q] for q in ["Q063", "Q064"]], ignore_index=True)
    prof_sm_valq = {q: empirical_profile(j_df if specs[q][0] else f_df, "pred", "c_tok") for q in val_qids}
    prof_st_valq = {q: empirical_profile(j_df if specs[q][0] else f_df, "strong_pred", "strong_c_tok") for q in val_qids}

    lam_grid = [1e-6, 1e-5, 5e-5, 1e-4, 5e-4]
    summary = {
        "per_query_dev_stats": {
            q: {
                "small_loss": compute_binary_metrics(dev_cal_dfs[q]["gold"], dev_cal_dfs[q]["pred"])["loss"],
                "strong_loss": compute_binary_metrics(dev_cal_dfs[q]["gold"], dev_cal_dfs[q]["strong_pred"])["loss"],
                "small_c_tok": float(dev_cal_dfs[q]["c_tok"].mean()),
                "strong_c_tok": float(dev_cal_dfs[q]["strong_c_tok"].mean()),
            }
            for q in dev_qids
        },
        "per_query_valq_stats": {
            q: {
                "small_loss": compute_binary_metrics(val_q_dfs[q]["gold"], val_q_dfs[q]["pred"])["loss"],
                "strong_loss": compute_binary_metrics(val_q_dfs[q]["gold"], val_q_dfs[q]["strong_pred"])["loss"],
                "small_c_tok": float(val_q_dfs[q]["c_tok"].mean()),
                "strong_c_tok": float(val_q_dfs[q]["strong_c_tok"].mean()),
            }
            for q in val_qids
        },
        "val_record_sweep": {
            sn: eval_selector_on_queries(val_rec_dfs, prof_sm_dev, prof_st_dev, lam_grid, lfp, lfn)
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        },
        "val_query_sweep": {
            sn: eval_selector_on_queries(val_q_dfs, prof_sm_valq, prof_st_valq, lam_grid, lfp, lfn)
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        },
    }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op19 complete! Summary saved to {out_path}")
    print("\n=== Per-query small vs strong (thinking=True) ===")
    for tag in ["per_query_dev_stats", "per_query_valq_stats"]:
        for q, s in summary[tag].items():
            print(f"  {q}: small_loss={s['small_loss']:.4f} ({s['small_c_tok']:.0f} tok) -> strong_loss={s['strong_loss']:.4f} ({s['strong_c_tok']:.0f} tok)")
    print("\n=== VAL-RECORD lambda sweep (balanced) ===")
    for r in summary["val_record_sweep"]["balanced"]:
        print(f"  lam={r['lambda']:.0e} picked_strong={r['n_strong_picked']}/5 sel_obj={r['sel_obj']:.4f} (small={r['small_obj']:.4f}, strong={r['strong_obj']:.4f})")


if __name__ == "__main__":
    asyncio.run(run_all())

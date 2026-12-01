"""Operator 8: Score Distribution Convolution & Order Statistics Operator (on Q064 Comparison Join)."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    extract_join_columns,
    format_record_fields,
    load_queries,
    load_slice,
)
from ..llm import SGLangClient, extract_label_probs_from_logprobs
from ..metrics import (
    LOSS_SCENARIOS,
    apply_platt_calibrator,
    calibration_metrics,
    compute_binary_metrics,
    fit_platt_calibrator,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR, load_splits

OP_DIR = RUNS_DIR / "op08_score_distribution_convolution"

SYSTEM_SCORE = (
    "You are a precise scoring judge rating how detailed and specific a product description is on a fixed integer scale.\n"
    "Output ONLY a single digit from 1 to L."
)


def build_score_prompt(row: pd.Series, L: int) -> tuple[str, list[str]]:
    text = format_record_fields(["description_json"], row)
    labels = [str(i) for i in range(1, L + 1)]
    rubric = (
        f"Rate the detail and specificity of this product description on a scale of 1 to {L}:\n"
        f"  1 = Empty, extremely vague, or 1 generic sentence\n"
        f"  {max(2, L//2)} = Moderate detail (some specs, materials, or uses)\n"
        f"  {L} = Highly detailed and specific (rich specs, dimensions, materials, quantities, and concrete uses)\n"
        f"Output ONLY a single integer from 1 to {L}."
    )
    return f"[Product Description]\n{text}\n\n[Rubric]\n{rubric}", labels


async def run_row_scores(split: str, L: int, client: SGLangClient) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"scores_Q064_{split}_L{L}.parquet"
    meta_path = OP_DIR / f"scores_Q064_{split}_L{L}.meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), float(json.loads(meta_path.read_text())["wall_s"])

    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")

    msgs = []
    valid = [str(i) for i in range(1, L + 1)]
    for d in doc_ids:
        prompt, _ = build_score_prompt(df_p.loc[d], L)
        msgs.append([{"role": "system", "content": SYSTEM_SCORE}, {"role": "user", "content": prompt}])

    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for d, resp in zip(doc_ids, resps):
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, valid)
        q_vec = [probs[str(i)] for i in range(1, L + 1)]
        exp_score = float(sum((i + 1) * q_vec[i] for i in range(L)))
        rows.append({
            "doc_id": d,
            "L": L,
            "exp_score": exp_score,
            "q_vec_json": json.dumps(q_vec),
            "valid_mass": float(mass),
            "c_tok": resp.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"split": split, "L": L, "n_rows": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


def compute_pair_conv_probs(df_scores: pd.DataFrame, df_base: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure CPU discrete convolution: P(S_x > S_y), P(S_x == S_y), and expected score diff."""
    t0 = time.perf_counter()
    q_map = {r.doc_id: np.array(json.loads(r.q_vec_json), dtype=np.float64) for r in df_scores.itertuples(index=False)}
    e_map = {r.doc_id: float(r.exp_score) for r in df_scores.itertuples(index=False)}
    L = len(next(iter(q_map.values())))
    # Upper-strict matrix M[i, j] = 1 if i > j else 0
    M_gt = np.tril(np.ones((L, L), dtype=np.float64), k=-1)
    M_eq = np.eye(L, dtype=np.float64)

    p_gt = np.empty(len(df_base), dtype=np.float64)
    p_eq = np.empty(len(df_base), dtype=np.float64)
    e_diff = np.empty(len(df_base), dtype=np.float64)
    for idx, r in enumerate(df_base.itertuples(index=False)):
        qx = q_map[r.left_doc_id]
        qy = q_map[r.right_doc_id]
        p_gt[idx] = float(qx @ M_gt @ qy)
        p_eq[idx] = float(qx @ M_eq @ qy)
        e_diff[idx] = e_map[r.left_doc_id] - e_map[r.right_doc_id]
    return p_gt, p_eq, e_diff, time.perf_counter() - t0


def evaluate_score_conv(
    df_scores: pd.DataFrame,
    df_base: pd.DataFrame,
    calibrator: Any,
    default_rate: float,
    tau: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
    use_exp_only: bool = False,
) -> dict[str, Any]:
    p_gt, p_eq, e_diff, cpu_s = compute_pair_conv_probs(df_scores, df_base)
    if use_exp_only:
        # Point-estimate expected score comparison (no distribution uncertainty band)
        pred_op = (e_diff > 0.0).astype(np.int64)
        # Diagonal is always 0 for strict comparison
        pred_op = np.where(df_base["is_diag"].to_numpy(), 0, pred_op)
        need_fb = np.zeros(len(df_base), dtype=bool)
        p_cal = p_gt
    else:
        # P(x > y) + 0.5 * P(x == y) gives symmetric continuous score; diagonal forced to 0
        raw_score = p_gt + 0.5 * p_eq
        p_cal = apply_platt_calibrator(calibrator, raw_score, default_rate=default_rate)
        is_diag = df_base["is_diag"].to_numpy(dtype=bool)
        conf = np.maximum(p_cal, 1.0 - p_cal)
        need_fb = (~is_diag) & (conf < tau)
        thresh = l_fp / (l_fp + l_fn)
        pred_conv = np.where(is_diag, 0, (p_cal >= thresh).astype(np.int64))
        pred_op = np.where(need_fb, df_base["pred"].to_numpy(), pred_conv)

    h_build = float(df_scores["c_tok"].sum())
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    c_op = (h_build / max(1, len(df_base))) + np.where(need_fb, c_base, 0.0)

    boot = paired_cluster_bootstrap(
        df_base["gold"].to_numpy(), pred_op, df_base["pred"].to_numpy(), c_op, c_base,
        df_base["left_parent_asin"].to_numpy(), l_fp=l_fp, l_fn=l_fn
    )
    return {
        "tau": tau,
        "use_exp_only": use_exp_only,
        "h_build_c_tok": h_build,
        "cpu_s": cpu_s,
        "fallback_rate": float(np.mean(need_fb)),
        "mean_tie_prob": float(np.mean(p_eq)),
        "cal_raw": calibration_metrics(df_base["gold"].to_numpy(), p_gt + 0.5 * p_eq),
        "cal_platt": calibration_metrics(df_base["gold"].to_numpy(), p_cal),
        "boot": boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    Ls = [5, 9]
    async with SGLangClient(concurrency=32) as client:
        b_tr = await ensure_baseline("Q064", "D_train", client=client)
        b_cal = await ensure_baseline("Q064", "D_cal", client=client)
        b_v = await ensure_baseline("Q064", "V", client=client)

        scores = {}
        for L in Ls:
            for sp in ["D_train", "D_cal", "V"]:
                scores[(L, sp)], _ = await run_row_scores(sp, L, client)

    summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}, "scale_amortization": {}}
    taus = [0.50, 0.70, 0.85, 0.95, 0.99]

    for L in Ls:
        p_gt_tr, p_eq_tr, _, _ = compute_pair_conv_probs(scores[(L, "D_train")], b_tr)
        nd_tr = ~b_tr["is_diag"].to_numpy(dtype=bool)
        cal = fit_platt_calibrator((p_gt_tr + 0.5 * p_eq_tr)[nd_tr], b_tr["gold"].to_numpy()[nd_tr])
        rate = float(b_tr["gold"].to_numpy()[nd_tr].mean())

        summary["dev_cal"][f"L={L}"] = {
            "grid": {
                sn: [evaluate_score_conv(scores[(L, "D_cal")], b_cal, cal, rate, t, lfp, lfn, False) for t in taus]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            },
            "exp_only": evaluate_score_conv(scores[(L, "D_cal")], b_cal, cal, rate, 0.50, 1.0, 1.0, True),
        }
        summary["val_record"][f"L={L}"] = {
            "grid": {
                sn: [evaluate_score_conv(scores[(L, "V")], b_v, cal, rate, t, lfp, lfn, False) for t in [0.50, 0.85, 0.95]]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            },
            "exp_only": evaluate_score_conv(scores[(L, "V")], b_v, cal, rate, 0.50, 1.0, 1.0, True),
        }
        # Scale amortization on V subsets (n = 10, 20, 40)
        v_docs = sorted(scores[(L, "V")]["doc_id"].tolist())
        srows = []
        for n_sub in [10, 20, 40]:
            sdocs = set(v_docs[:n_sub])
            sc_sub = scores[(L, "V")][scores[(L, "V")]["doc_id"].isin(sdocs)]
            b_sub = b_v[b_v["left_doc_id"].isin(sdocs) & b_v["right_doc_id"].isin(sdocs)]
            ev = evaluate_score_conv(sc_sub, b_sub, cal, rate, 0.85, 1.0, 1.0, False)
            srows.append({
                "n": n_sub, "N": len(b_sub), "h_build": ev["h_build_c_tok"],
                "fb": ev["fallback_rate"], "cost_ratio": ev["boot"]["cost_ratio"],
                "delta_loss": ev["boot"]["delta_loss"], "ci95": ev["boot"]["delta_loss_ci95"],
            })
        summary["scale_amortization"][f"L={L}"] = srows

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op08 complete! Summary saved to {out_path}")
    for L in Ls:
        print(f"\n=== Q064 DEV D_cal L={L} (balanced) ===")
        for g in summary["dev_cal"][f"L={L}"]["grid"]["balanced"]:
            b = g["boot"]
            print(f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}")
        eo = summary["dev_cal"][f"L={L}"]["exp_only"]["boot"]
        print(f"  [EXP-ONLY] dLoss={eo['delta_loss']:+.4f} CI={eo['delta_loss_ci95']} cost_ratio={eo['cost_ratio']:.3f}")
        print(f"=== Q064 VAL-RECORD V L={L} (balanced) ===")
        for g in summary["val_record"][f"L={L}"]["grid"]["balanced"]:
            b = g["boot"]
            print(f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}")


if __name__ == "__main__":
    asyncio.run(run_all())

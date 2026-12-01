"""Operator 9: Concrete Anchor Binning Choice Operator (Semantic Quicksort / B+ Tree Partitioning on Q064)."""
from __future__ import annotations

import asyncio
import json
import string
import time
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    format_record_fields,
    load_slice,
)
from ..llm import SGLangClient, extract_label_probs_from_logprobs
from ..metrics import (
    LOSS_SCENARIOS,
    apply_platt_calibrator,
    calibration_metrics,
    fit_platt_calibrator,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR, load_splits

OP_DIR = RUNS_DIR / "op09_anchor_binning_choice"

SYSTEM_ANCHOR_BIN = (
    "You are a precise ordering judge placing a target product description into the correct rank interval "
    "relative to sorted concrete Anchor descriptions (Anchor 1 < Anchor 2 < ... < Anchor m in detail and specificity).\n"
    "Output ONLY a single uppercase letter."
)


def select_and_sort_anchors_from_d_train(
    b_tr: pd.DataFrame, m: int
) -> tuple[list[str], float]:
    """Select m anchors from D_train by observable text-length quantiles, then sort them using Qwen3.5-9B pairwise calls (fully billed!)."""
    df_p = load_slice("products_sf100").set_index("doc_id")
    d_docs = sorted(b_tr["left_doc_id"].unique().tolist())
    lengths = [(len(format_record_fields(["description_json"], df_p.loc[d])), d) for d in d_docs]
    lengths.sort()
    # Pick m evenly spaced quantiles (purely observable length feature, zero label leakage!)
    idxs = [int(round((i + 0.5) * len(lengths) / m)) for i in range(m)]
    idxs = [min(len(lengths) - 1, max(0, ix)) for ix in idxs]
    cand = [lengths[ix][1] for ix in idxs]

    # Sort anchors strictly using Qwen3.5-9B's own pairwise predictions (never gold!), billing all m*(m-1) comparisons
    pmap = {(r.left_doc_id, r.right_doc_id): (int(r.pred), float(r.c_tok)) for r in b_tr.itertuples(index=False)}
    wins = {d: 0 for d in cand}
    sort_cost = 0.0
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            p, c = pmap[(cand[i], cand[j])]
            sort_cost += c
            if p == 1:
                wins[cand[i]] += 1
    # Ascending order: least detailed -> most detailed
    sorted_anchors = sorted(cand, key=lambda d: (wins[d], len(format_record_fields(["description_json"], df_p.loc[d]))))
    return sorted_anchors, sort_cost


async def run_anchor_binning(
    split: str, m: int, anchors: list[str], client: SGLangClient
) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"binning_Q064_{split}_m{m}.parquet"
    meta_path = OP_DIR / f"binning_Q064_{split}_m{m}.meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), float(json.loads(meta_path.read_text())["wall_s"])

    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")

    # Shared prefix contains all m concrete anchors in ascending order -> maximizes KV prefix cache reuse!
    anchor_blocks = [
        f"=== Anchor {i+1} ===\n{format_record_fields(['description_json'], df_p.loc[a])}"
        for i, a in enumerate(anchors)
    ]
    labels = list(string.ascii_uppercase[: m + 1])
    opt_lines = [f"{labels[0]} = Less detailed than Anchor 1"]
    for i in range(1, m):
        opt_lines.append(f"{labels[i]} = Between Anchor {i} and Anchor {i+1}")
    opt_lines.append(f"{labels[m]} = More detailed than Anchor {m}")
    shared_prefix = (
        "[Sorted Reference Anchors (Anchor 1 = least detailed ... Anchor "
        f"{m} = most detailed)]\n"
        + "\n\n".join(anchor_blocks)
        + "\n\n[Intervals]\n"
        + "\n".join(opt_lines)
        + "\n\n"
    )

    msgs = []
    for d in doc_ids:
        target_text = format_record_fields(["description_json"], df_p.loc[d])
        prompt = (
            shared_prefix
            + f"[Target Product Description]\n{target_text}\n\n"
            + f"[Task]\nWhich interval does the Target Product Description belong to?\n"
            + f"Output ONLY a single letter from: {', '.join(labels)}."
        )
        msgs.append([{"role": "system", "content": SYSTEM_ANCHOR_BIN}, {"role": "user", "content": prompt}])

    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for d, resp in zip(doc_ids, resps):
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, labels)
        q_vec = [probs[ch] for ch in labels]
        rows.append({
            "doc_id": d,
            "m": m,
            "pred_bin": int(np.argmax(q_vec)),
            "q_vec_json": json.dumps(q_vec),
            "valid_mass": float(mass),
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "c_tok": resp.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"split": split, "m": m, "n_rows": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


def compute_bin_probs(df_bins: pd.DataFrame, df_base: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    q_map = {r.doc_id: np.array(json.loads(r.q_vec_json), dtype=np.float64) for r in df_bins.itertuples(index=False)}
    B = len(next(iter(q_map.values())))
    M_gt = np.tril(np.ones((B, B), dtype=np.float64), k=-1)
    M_eq = np.eye(B, dtype=np.float64)

    p_gt = np.empty(len(df_base), dtype=np.float64)
    p_eq = np.empty(len(df_base), dtype=np.float64)
    for idx, r in enumerate(df_base.itertuples(index=False)):
        qx = q_map[r.left_doc_id]
        qy = q_map[r.right_doc_id]
        p_gt[idx] = float(qx @ M_gt @ qy)
        p_eq[idx] = float(qx @ M_eq @ qy)

    # Bin skew: sum(n_b^2) / n^2 (uniform is 1/(m+1))
    counts = np.bincount(df_bins["pred_bin"].to_numpy(), minlength=B)
    skew_ratio = float(np.sum(counts ** 2) / (len(df_bins) ** 2))
    return p_gt, p_eq, skew_ratio


def evaluate_binning(
    df_bins: pd.DataFrame,
    df_base: pd.DataFrame,
    sort_cost: float,
    calibrator: Any,
    default_rate: float,
    tau: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    p_gt, p_eq, skew_ratio = compute_bin_probs(df_bins, df_base)
    raw_score = p_gt + 0.5 * p_eq
    p_cal = apply_platt_calibrator(calibrator, raw_score, default_rate=default_rate)
    is_diag = df_base["is_diag"].to_numpy(dtype=bool)
    conf = np.maximum(p_cal, 1.0 - p_cal)
    need_fb = (~is_diag) & (conf < tau)
    thresh = l_fp / (l_fp + l_fn)
    pred_bin = np.where(is_diag, 0, (p_cal >= thresh).astype(np.int64))
    pred_op = np.where(need_fb, df_base["pred"].to_numpy(), pred_bin)

    h_build = float(df_bins["c_tok"].sum()) + sort_cost
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    c_op = (h_build / max(1, len(df_base))) + np.where(need_fb, c_base, 0.0)

    boot = paired_cluster_bootstrap(
        df_base["gold"].to_numpy(), pred_op, df_base["pred"].to_numpy(), c_op, c_base,
        df_base["left_parent_asin"].to_numpy(), l_fp=l_fp, l_fn=l_fn
    )
    return {
        "tau": tau,
        "h_bin_c_tok": float(df_bins["c_tok"].sum()),
        "h_sort_c_tok": sort_cost,
        "mean_prompt_tokens": float(df_bins["prompt_tokens"].mean()),
        "cache_hit_ratio": float(df_bins["cached_tokens"].sum() / max(1, df_bins["prompt_tokens"].sum())),
        "bin_skew_sum_sq": skew_ratio,
        "fallback_rate": float(np.mean(need_fb)),
        "cal_raw": calibration_metrics(df_base["gold"].to_numpy(), raw_score),
        "cal_platt": calibration_metrics(df_base["gold"].to_numpy(), p_cal),
        "boot": boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    ms = [2, 4, 8]
    async with SGLangClient(concurrency=32) as client:
        b_tr = await ensure_baseline("Q064", "D_train", client=client)
        b_cal = await ensure_baseline("Q064", "D_cal", client=client)
        b_v = await ensure_baseline("Q064", "V", client=client)

        anchors_by_m: dict[int, tuple[list[str], float]] = {}
        bins: dict[tuple[int, str], pd.DataFrame] = {}
        for m in ms:
            anchors, scost = select_and_sort_anchors_from_d_train(b_tr, m)
            anchors_by_m[m] = (anchors, scost)
            for sp in ["D_train", "D_cal", "V"]:
                bins[(m, sp)], _ = await run_anchor_binning(sp, m, anchors, client)

    summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}}
    taus = [0.50, 0.70, 0.85, 0.95]

    for m in ms:
        _, scost = anchors_by_m[m]
        p_gt_tr, p_eq_tr, _ = compute_bin_probs(bins[(m, "D_train")], b_tr)
        nd_tr = ~b_tr["is_diag"].to_numpy(dtype=bool)
        cal = fit_platt_calibrator((p_gt_tr + 0.5 * p_eq_tr)[nd_tr], b_tr["gold"].to_numpy()[nd_tr])
        rate = float(b_tr["gold"].to_numpy()[nd_tr].mean())

        summary["dev_cal"][f"m={m}"] = {
            sn: [evaluate_binning(bins[(m, "D_cal")], b_cal, scost, cal, rate, t, lfp, lfn) for t in taus]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
        summary["val_record"][f"m={m}"] = {
            sn: [evaluate_binning(bins[(m, "V")], b_v, scost, cal, rate, t, lfp, lfn) for t in [0.50, 0.85, 0.95]]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op09 complete! Summary saved to {out_path}")
    for m in ms:
        print(f"\n=== Q064 DEV D_cal m={m} (balanced) ===")
        for g in summary["dev_cal"][f"m={m}"]["balanced"]:
            b = g["boot"]
            print(f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} cache={g['cache_hit_ratio']:.2f} skew={g['bin_skew_sum_sq']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}")
        print(f"=== Q064 VAL-RECORD V m={m} (balanced) ===")
        for g in summary["val_record"][f"m={m}"]["balanced"]:
            b = g["boot"]
            print(f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} cache={g['cache_hit_ratio']:.2f} skew={g['bin_skew_sum_sq']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}")


if __name__ == "__main__":
    asyncio.run(run_all())

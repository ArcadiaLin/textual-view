"""Operator 16: Field-Level Diff Residual Judge Operator (CPU Diff -> Compact View -> Qwen3.5-9B)."""
from __future__ import annotations

import asyncio
import difflib
import json
import re
import time
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
    SYSTEM_PROMPT_JOIN,
    extract_join_columns,
    load_queries,
    load_slice,
    parse_verdict,
    render_field_value,
)
from ..llm import SGLangClient, extract_label_probs_from_logprobs
from ..metrics import (
    LOSS_SCENARIOS,
    compute_binary_metrics,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op16_field_diff_residual"


def compute_field_diff(text_l: str, text_r: str) -> tuple[str, float]:
    """Sentence/line-level CPU diff preserving identity and marking shared vs unique segments."""
    toks_l = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text_l) if s.strip()]
    toks_r = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text_r) if s.strip()]
    if not toks_l and not toks_r:
        return "(both empty)", 1.0
    sm = difflib.SequenceMatcher(None, toks_l, toks_r, autojunk=False)
    shared, only_l, only_r = [], [], []
    common_chars = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            seg = " ".join(toks_l[i1:i2])
            shared.append(seg)
            common_chars += len(seg)
        elif tag == "replace":
            only_l.append(" ".join(toks_l[i1:i2]))
            only_r.append(" ".join(toks_r[j1:j2]))
        elif tag == "delete":
            only_l.append(" ".join(toks_l[i1:i2]))
        elif tag == "insert":
            only_r.append(" ".join(toks_r[j1:j2]))

    denom = max(1, len(text_l) + len(text_r))
    overlap_ratio = (2.0 * common_chars) / denom
    parts = []
    if shared:
        parts.append("  [SHARED]: " + " | ".join(shared))
    parts.append("  [ONLY LEFT]: " + (" | ".join(only_l) if only_l else "(none)"))
    parts.append("  [ONLY RIGHT]: " + (" | ".join(only_r) if only_r else "(none)"))
    return "\n".join(parts), overlap_ratio


async def run_diff_on_split(
    qid: str, split: str, df_base: pd.DataFrame, client: SGLangClient
) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"diff_{qid}_{split}.parquet"
    meta_path = OP_DIR / f"diff_{qid}_{split}.meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), float(json.loads(meta_path.read_text())["cpu_s"])

    q = load_queries()[qid]
    df_p = load_slice("products_sf100").set_index("doc_id")
    l_a, l_cols, r_a, r_cols = extract_join_columns(q)
    cols = list(dict.fromkeys(l_cols + r_cols))
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])

    t_cpu0 = time.perf_counter()
    msgs = []
    overlaps = []
    for r in df_base.itertuples(index=False):
        row_l = df_p.loc[r.left_doc_id]
        row_r = df_p.loc[r.right_doc_id]
        field_blocks = []
        ov_list = []
        for c in cols:
            tl = render_field_value(c, row_l[c])
            tr = render_field_value(c, row_r[c])
            dtxt, ov = compute_field_diff(tl, tr)
            field_blocks.append(f"### Field: {c}\n{dtxt}")
            ov_list.append(ov)
        overlaps.append(float(np.mean(ov_list)))
        prompt = (
            f"[Condition (Left={l_a}, Right={r_a})]\n{cond}\n\n"
            "[Field-Level Diff View]\n"
            + "\n\n".join(field_blocks)
            + "\n\n[Task]\nBased strictly on the Shared and Unique Left/Right fields above, does (Left, Right) satisfy [Condition]?\n"
            "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        msgs.append([{"role": "system", "content": SYSTEM_PROMPT_JOIN}, {"role": "user", "content": prompt}])
    cpu_s = time.perf_counter() - t_cpu0

    resps, wall_s = await client.chat_batch(msgs, max_tokens=16, temperature=0.0, enable_thinking=False)
    rows = []
    for idx, (ov, resp) in enumerate(zip(overlaps, resps)):
        pred = parse_verdict(resp.content)
        rows.append({
            "row_idx": idx,
            "overlap_ratio": ov,
            "pred_diff": int(pred) if pred is not None else 0,
            "parse_ok": pred is not None,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "c_tok": resp.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"qid": qid, "split": split, "cpu_s": cpu_s, "wall_s": wall_s}, indent=2))
    return out_df, cpu_s


def evaluate_diff_gated(df_base: pd.DataFrame, df_diff: pd.DataFrame, min_overlap: float) -> dict[str, Any]:
    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = df_base["left_parent_asin"].to_numpy()

    use_diff = df_diff["overlap_ratio"].to_numpy() >= min_overlap
    p_op = np.where(use_diff, df_diff["pred_diff"].to_numpy(dtype=np.int64), p_base)
    c_op = np.where(use_diff, df_diff["c_tok"].to_numpy(dtype=np.float64), c_base)

    boot = paired_cluster_bootstrap(y_true, p_op, p_base, c_op, c_base, clusters)
    return {
        "min_overlap": min_overlap,
        "diff_trigger_rate": float(np.mean(use_diff)),
        "mean_overlap_all": float(df_diff["overlap_ratio"].mean()),
        "p90_overlap_all": float(np.quantile(df_diff["overlap_ratio"], 0.90)),
        "prompt_token_ratio_when_diff": float(
            df_diff.loc[use_diff, "prompt_tokens"].sum() / max(1, df_base.loc[use_diff, "prompt_tokens"].sum())
        ) if np.any(use_diff) else 1.0,
        "boot_balanced": boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    dev_qids = ["Q089", "Q064", "Q086"]
    val_qids = ["Q081", "Q069"]
    summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}, "val_query": {}}

    async with SGLangClient(concurrency=32) as client:
        for qid in dev_qids:
            for sp, sec in [("D_cal", "dev_cal"), ("V", "val_record")]:
                b = await ensure_baseline(qid, sp, client=client)
                d, cpu_s = await run_diff_on_split(qid, sp, b, client)
                summary[sec][qid] = {
                    "cpu_s": cpu_s,
                    "gold_pos": int(b["gold"].sum()),
                    "by_threshold": [evaluate_diff_gated(b, d, th) for th in [0.0, 0.25, 0.50]],
                }
        for qid in val_qids:
            b = await ensure_baseline(qid, "V", client=client)
            d, cpu_s = await run_diff_on_split(qid, "V", b, client)
            summary["val_query"][qid] = {
                "cpu_s": cpu_s,
                "gold_pos": int(b["gold"].sum()),
                "by_threshold": [evaluate_diff_gated(b, d, th) for th in [0.0, 0.25, 0.50]],
            }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op16 complete! Summary saved to {out_path}")
    for sec in ["dev_cal", "val_record", "val_query"]:
        print(f"\n=== {sec.upper()} ===")
        for qid, r in summary[sec].items():
            g0 = r["by_threshold"][0]
            g25 = r["by_threshold"][1]
            print(
                f"  {qid} (pos={r['gold_pos']}): ov_mean={g0['mean_overlap_all']:.3f} ov_p90={g0['p90_overlap_all']:.3f} | "
                f"all-diff: pt_ratio={g0['prompt_token_ratio_when_diff']:.3f} dLoss={g0['boot_balanced']['delta_loss']:+.4f} CI={g0['boot_balanced']['delta_loss_ci95']} cost={g0['boot_balanced']['cost_ratio']:.3f} | "
                f"ov>=0.25: trig={g25['diff_trigger_rate']:.3f} dLoss={g25['boot_balanced']['delta_loss']:+.4f} cost={g25['boot_balanced']['cost_ratio']:.3f}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

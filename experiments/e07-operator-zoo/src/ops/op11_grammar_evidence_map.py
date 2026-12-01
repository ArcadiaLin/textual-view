"""Operator 11: Grammar-Constrained Evidence Materialization Operator (LLM-Map) with Cross-Query Amortization."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    extract_filter_columns,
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
from ..splits import RUNS_DIR, load_splits

OP_DIR = RUNS_DIR / "op11_grammar_evidence_map"

SYSTEM_MAP_DETAILS = (
    "You are a precise structured-evidence extractor. Extract ONLY facts explicitly present in the given Product Details.\n"
    "Output valid compact JSON with keys: "
    '{"brand": str|null, "manufacturer": str|null, "release_year": int|null, "country_of_origin": str|null, '
    '"best_seller_ranks": [int], "dimensions_summary": str|null, "warranty": str|null}. '
    "Use null (or []) if NOT explicitly stated. Do NOT guess."
)

SYSTEM_MAP_DESC = (
    "You are a precise structured-evidence extractor. Extract ONLY facts explicitly present in the given Product Description.\n"
    "Output valid compact JSON with keys: "
    '{"primary_role": "material"|"tool"|"both"|"other"|null, "craft_domain": str|null, '
    '"intended_users": [str], "color_finish": str|null, "key_use_cases": [str]}. '
    "Use null (or []) if NOT explicitly stated. Keep values ultra-concise."
)


async def materialize_column_view(
    slice_name: str, col: str, split: str, client: SGLangClient
) -> pd.DataFrame:
    cache_path = OP_DIR / f"map_{slice_name}_{col}_{split}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"][slice_name][split])
    df_s = load_slice(slice_name).set_index("doc_id")
    sys_p = SYSTEM_MAP_DETAILS if col == "details_json" else SYSTEM_MAP_DESC

    msgs = []
    raw_lens = []
    for d in doc_ids:
        raw_txt = render_field_value(col, df_s.loc[d][col])
        raw_lens.append(len(raw_txt))
        msgs.append([
            {"role": "system", "content": sys_p},
            {"role": "user", "content": f"[{col}]\n{raw_txt}\n\nOutput ONLY the compact JSON object:"},
        ])
    resps, _ = await client.chat_batch(msgs, max_tokens=256, temperature=0.0, enable_thinking=False, logprobs=False)
    rows = []
    for d, rlen, resp in zip(doc_ids, raw_lens, resps):
        txt = resp.content.strip()
        # Strip markdown fences if present
        if txt.startswith("```"):
            lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
            txt = "\n".join(lines).strip()
        valid_json = False
        try:
            obj = json.loads(txt)
            txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            valid_json = True
        except Exception:
            pass
        rows.append({
            "doc_id": d,
            "col": col,
            "raw_len_chars": rlen,
            "view_len_chars": len(txt),
            "compression_ratio": len(txt) / max(1, rlen),
            "valid_json": valid_json,
            "view_text": txt,
            "c_tok_build": resp.c_tok,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    return out_df


async def eval_query_on_view(
    qid: str,
    split: str,
    is_join: bool,
    df_base: pd.DataFrame,
    view_df: pd.DataFrame,
    client: SGLangClient,
    tau_fb: float = 0.85,
) -> dict[str, Any]:
    cache_path = OP_DIR / f"exec_{qid}_{split}.parquet"
    vmap = {r.doc_id: (r.view_text, r.valid_json) for r in view_df.itertuples(index=False)}
    q = load_queries()[qid]
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])

    if cache_path.exists():
        df_exec = pd.read_parquet(cache_path)
    else:
        msgs = []
        sys_p = SYSTEM_PROMPT_JOIN if is_join else SYSTEM_PROMPT_FILTER
        for r in df_base.itertuples(index=False):
            if is_join:
                l_a, _, r_a, _ = extract_join_columns(q)
                vt_l, _ = vmap[r.left_doc_id]
                vt_r, _ = vmap[r.right_doc_id]
                prompt = (
                    f"[Condition]\n{cond}\n\n"
                    f"[Left Extracted View ({l_a})]\n{vt_l}\n\n"
                    f"[Right Extracted View ({r_a})]\n{vt_r}\n\n"
                    "[Task]\nDoes the (Left, Right) pair satisfy [Condition]?\n"
                    "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
                )
            else:
                vt, _ = vmap[r.doc_id]
                prompt = (
                    f"[Condition]\n{cond}\n\n"
                    f"[Extracted Record View]\n{vt}\n\n"
                    "[Task]\nDoes the record satisfy [Condition]?\n"
                    "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
                )
            msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": prompt}])
        resps, _ = await client.chat_batch(msgs, max_tokens=16, temperature=0.0, enable_thinking=False)
        rows = []
        for idx, resp in enumerate(resps):
            pred = parse_verdict(resp.content)
            probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, ["TRUE", "FALSE"], "<answer>")
            p_t = probs["TRUE"] if mass > 0 else (float(pred) if pred is not None else 0.5)
            rows.append({
                "row_idx": idx,
                "pred_view": int(pred) if pred is not None else 0,
                "parse_ok": pred is not None,
                "p_true": p_t,
                "c_tok_exec": resp.c_tok,
            })
        df_exec = pd.DataFrame(rows)
        df_exec.to_parquet(cache_path, index=False)

    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_base["left_parent_asin"] if is_join else df_base["parent_asin"]).to_numpy()

    # Pure view execution vs view + confidence fallback to raw baseline
    p_v = df_exec["pred_view"].to_numpy(dtype=np.int64)
    c_v = df_exec["c_tok_exec"].to_numpy(dtype=np.float64)
    h_build = float(view_df["c_tok_build"].sum())
    c_v_with_build = c_v + (h_build / max(1, len(df_base)))

    conf = np.maximum(df_exec["p_true"].to_numpy(), 1.0 - df_exec["p_true"].to_numpy())
    need_fb = (~df_exec["parse_ok"].to_numpy(dtype=bool)) | (conf < tau_fb)
    p_fb = np.where(need_fb, p_base, p_v)
    c_fb_with_build = c_v_with_build + np.where(need_fb, c_base, 0.0)

    # Compute minimum reuse count M* to break even on build cost: M * (C_base - C_exec) > H_build
    saving_per_query = float(np.sum(c_base) - np.sum(c_v))
    min_reuse = (h_build / saving_per_query) if saving_per_query > 0 else float("inf")

    return {
        "qid": qid,
        "split": split,
        "h_build_c_tok": h_build,
        "c_exec_total": float(np.sum(c_v)),
        "c_base_total": float(np.sum(c_base)),
        "saving_per_query_c_tok": saving_per_query,
        "min_reuse_queries_to_breakeven": min_reuse,
        "mean_compression_ratio": float(view_df["compression_ratio"].mean()),
        "valid_json_rate": float(view_df["valid_json"].mean()),
        "pure_view_vs_base": paired_cluster_bootstrap(y_true, p_v, p_base, c_v_with_build, c_base, clusters),
        "pure_view_exec_only_cost": paired_cluster_bootstrap(y_true, p_v, p_base, c_v, c_base, clusters),
        "fb_tau085_rate": float(np.mean(need_fb)),
        "fb_tau085_vs_base": paired_cluster_bootstrap(y_true, p_fb, p_base, c_fb_with_build, c_base, clusters),
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    async with SGLangClient(concurrency=32) as client:
        # 1. Materialize details_json & description_json views on products_sf1000 (D_cal, V) and products_sf100 (D_cal, V)
        v_p1000_det_cal = await materialize_column_view("products_sf1000", "details_json", "D_cal", client)
        v_p1000_det_v = await materialize_column_view("products_sf1000", "details_json", "V", client)
        v_p100_det_cal = await materialize_column_view("products_sf100", "details_json", "D_cal", client)
        v_p100_det_v = await materialize_column_view("products_sf100", "details_json", "V", client)
        v_p100_desc_cal = await materialize_column_view("products_sf100", "description_json", "D_cal", client)
        v_p100_desc_v = await materialize_column_view("products_sf100", "description_json", "V", client)

        # 2. Ensure baselines & evaluate
        summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}, "val_query": {}}
        dev_specs = [
            ("Q010", False, "D_cal", v_p1000_det_cal),
            ("Q037", False, "D_cal", v_p1000_det_cal),
            ("Q068", True, "D_cal", v_p100_det_cal),
            ("Q063", True, "D_cal", v_p100_desc_cal),
            ("Q083", True, "D_cal", v_p100_desc_cal),
        ]
        for qid, is_j, sp, vdf in dev_specs:
            b = await ensure_baseline(qid, sp, client=client)
            summary["dev_cal"][qid] = await eval_query_on_view(qid, sp, is_j, b, vdf, client)

        val_rec_specs = [
            ("Q010", False, "V", v_p1000_det_v),
            ("Q037", False, "V", v_p1000_det_v),
            ("Q068", True, "V", v_p100_det_v),
            ("Q063", True, "V", v_p100_desc_v),
            ("Q083", True, "V", v_p100_desc_v),
        ]
        for qid, is_j, sp, vdf in val_rec_specs:
            b = await ensure_baseline(qid, sp, client=client)
            summary["val_record"][qid] = await eval_query_on_view(qid, sp, is_j, b, vdf, client)

        val_q_specs = [
            ("Q036", False, "V", v_p1000_det_v),
            ("Q080", True, "V", v_p100_det_v),
            ("Q082", True, "V", v_p100_desc_v),
        ]
        for qid, is_j, sp, vdf in val_q_specs:
            b = await ensure_baseline(qid, sp, client=client)
            summary["val_query"][qid] = await eval_query_on_view(qid, sp, is_j, b, vdf, client)

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op11 complete! Summary saved to {out_path}")
    for sec in ["dev_cal", "val_record", "val_query"]:
        print(f"\n=== {sec.upper()} ===")
        for qid, r in summary[sec].items():
            pv = r["pure_view_vs_base"]
            eo = r["pure_view_exec_only_cost"]
            print(
                f"  {qid}: comp={r['mean_compression_ratio']:.2f} json_ok={r['valid_json_rate']:.2f} "
                f"dLoss={pv['delta_loss']:+.4f} CI={pv['delta_loss_ci95']} "
                f"cost_w_build={pv['cost_ratio']:.3f} cost_exec_only={eo['cost_ratio']:.3f} M*={r['min_reuse_queries_to_breakeven']:.2f}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

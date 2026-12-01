"""Operator 10: Fixed-Prefix Single-Label Readout & KV Fork Probe Operator (Cold vs Warm Prefix Cache)."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
    SYSTEM_PROMPT_FILTER,
    extract_filter_columns,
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

OP_DIR = RUNS_DIR / "op10_kv_fork_probe"

SYSTEM_KV_FORK = (
    "You are a precise data judge. Read the provided Record Document, then answer the short Question at the end.\n"
    "Output ONLY a single letter: Y (for TRUE) or N (for FALSE)."
)


async def run_multi_predicate_kv_fork(
    group_name: str,
    qids: list[str],
    slice_name: str,
    split: str,
    baselines: dict[str, pd.DataFrame],
    client: SGLangClient,
) -> dict[str, Any]:
    cache_path = OP_DIR / f"kvfork_{group_name}_{split}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    queries = load_queries()
    df_s = load_slice(slice_name).set_index("doc_id")
    # Common doc_ids across all qids in group
    doc_ids = baselines[qids[0]]["doc_id"].tolist()
    cols = extract_filter_columns(queries[qids[0]])

    # Build shared-prefix messages: [Document FIRST] + [Short Question Suffix]
    # Order A (warm KV fork): for each doc, send all k predicates back-to-back (doc stays hot in radix cache)
    warm_msgs = []
    warm_meta = []
    doc_lens = {}
    for d in doc_ids:
        doc_text = format_record_fields(cols, df_s.loc[d])
        doc_lens[d] = len(doc_text)
        prefix = f"[Record Document]\n{doc_text}\n\n"
        for qid in qids:
            cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", queries[qid]["filter"])
            prompt = prefix + f"[Question]\nDoes the document satisfy: {cond}\nAnswer (Y or N):"
            warm_msgs.append([{"role": "system", "content": SYSTEM_KV_FORK}, {"role": "user", "content": prompt}])
            warm_meta.append((d, qid))

    # Order B (query-major / cold cross-query): flush cache, send all docs for q1, then q2, then q3
    # (measures baseline when document prefix is NOT shared across queries or evicted)
    cold_msgs = []
    for qid in qids:
        cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", queries[qid]["filter"])
        for d in doc_ids:
            doc_text = format_record_fields(cols, df_s.loc[d])
            prompt = f"[Record Document]\n{doc_text}\n\n[Question]\nDoes the document satisfy: {cond}\nAnswer (Y or N):"
            cold_msgs.append([{"role": "system", "content": SYSTEM_KV_FORK}, {"role": "user", "content": prompt}])

    # 1. Measure warm KV fork (doc-major grouping, concurrency=16 so forks for same doc hit radix cache!)
    await client.flush_cache()
    t0 = time.perf_counter()
    # Process in doc-grouped waves: first prime prefix with q0 for a wave of 16 docs, then fork q1..qk immediately
    warm_resps_all = [None] * len(warm_msgs)
    k = len(qids)
    wave_docs = 16
    for w_start in range(0, len(doc_ids), wave_docs):
        w_end = min(len(doc_ids), w_start + wave_docs)
        # Wave step 0: prefill doc prefix with first predicate
        step0_idxs = [i * k + 0 for i in range(w_start, w_end)]
        r0, _ = await client.chat_batch([warm_msgs[idx] for idx in step0_idxs], max_tokens=2, temperature=0.0, enable_thinking=False)
        for idx, resp in zip(step0_idxs, r0):
            warm_resps_all[idx] = resp
        # Wave steps 1..k-1: fork all remaining predicates immediately while KV prefix is hot!
        fork_idxs = [i * k + j for i in range(w_start, w_end) for j in range(1, k)]
        rf, _ = await client.chat_batch([warm_msgs[idx] for idx in fork_idxs], max_tokens=2, temperature=0.0, enable_thinking=False)
        for idx, resp in zip(fork_idxs, rf):
            warm_resps_all[idx] = resp
    warm_wall_s = time.perf_counter() - t0

    # 2. Measure cold query-major single-token readout (flush cache between queries!)
    cold_wall_s = 0.0
    cold_c_tok = 0.0
    cold_cached = 0
    cold_prompt = 0
    for q_idx in range(k):
        await client.flush_cache()
        q_msgs = cold_msgs[q_idx * len(doc_ids) : (q_idx + 1) * len(doc_ids)]
        rc, ws = await client.chat_batch(q_msgs, max_tokens=2, temperature=0.0, enable_thinking=False)
        cold_wall_s += ws
        cold_c_tok += sum(r.c_tok for r in rc)
        cold_cached += sum(r.cached_tokens for r in rc)
        cold_prompt += sum(r.prompt_tokens for r in rc)

    # Parse warm results per query & compare with standard baseline
    rows = []
    for (d, qid), resp in zip(warm_meta, warm_resps_all):
        assert resp is not None
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, ["Y", "N"])
        p_y = probs["Y"] if mass > 0 else 0.5
        rows.append({
            "doc_id": d,
            "query_id": qid,
            "doc_len_chars": doc_lens[d],
            "p_y_raw": p_y,
            "pred_raw": int(p_y >= 0.5),
            "valid_mass": mass,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
            "c_tok": resp.c_tok,
        })
    df_warm = pd.DataFrame(rows)
    df_warm.to_parquet(OP_DIR / f"kvfork_{group_name}_{split}.parquet", index=False)

    per_query = {}
    all_y, all_pop, all_pbs, all_cop, all_cbs, all_cl = [], [], [], [], [], []
    for qid in qids:
        dfb = baselines[qid].set_index("doc_id")
        dfw = df_warm[df_warm["query_id"] == qid].set_index("doc_id").loc[dfb.index]
        y_t = dfb["gold"].to_numpy(dtype=np.int64)
        p_op = dfw["pred_raw"].to_numpy(dtype=np.int64)
        p_bs = dfb["pred"].to_numpy(dtype=np.int64)
        c_op = dfw["c_tok"].to_numpy(dtype=np.float64)
        c_bs = dfb["c_tok"].to_numpy(dtype=np.float64)
        cl = dfb["parent_asin"].to_numpy()
        all_y.append(y_t); all_pop.append(p_op); all_pbs.append(p_bs)
        all_cop.append(c_op); all_cbs.append(c_bs); all_cl.append(cl)
        per_query[qid] = {
            "cache_hit_ratio": float(dfw["cached_tokens"].sum() / max(1, dfw["prompt_tokens"].sum())),
            "cal_raw": calibration_metrics(y_t, dfw["p_y_raw"].to_numpy()),
            "boot_balanced": paired_cluster_bootstrap(y_t, p_op, p_bs, c_op, c_bs, cl, 1.0, 1.0),
        }

    pooled_boot = paired_cluster_bootstrap(
        np.concatenate(all_y), np.concatenate(all_pop), np.concatenate(all_pbs),
        np.concatenate(all_cop), np.concatenate(all_cbs), np.concatenate(all_cl), 1.0, 1.0
    )

    # Length strata on warm vs baseline
    q33, q66 = np.quantile(df_warm["doc_len_chars"], [0.333, 0.667])
    len_strata = {}
    for label, mask in [
        ("short", df_warm["doc_len_chars"] <= q33),
        ("medium", (df_warm["doc_len_chars"] > q33) & (df_warm["doc_len_chars"] <= q66)),
        ("long", df_warm["doc_len_chars"] > q66),
    ]:
        sub = df_warm[mask]
        len_strata[label] = {
            "n": int(len(sub)),
            "mean_len_chars": float(sub["doc_len_chars"].mean()),
            "cache_hit_ratio": float(sub["cached_tokens"].sum() / max(1, sub["prompt_tokens"].sum())),
            "mean_c_tok": float(sub["c_tok"].mean()),
        }

    result = {
        "group_name": group_name,
        "qids": qids,
        "split": split,
        "n_docs": len(doc_ids),
        "k_branches": k,
        "warm_wall_s": warm_wall_s,
        "cold_wall_s": cold_wall_s,
        "wall_speedup_warm_vs_cold": cold_wall_s / max(1e-6, warm_wall_s),
        "warm_c_tok_total": float(df_warm["c_tok"].sum()),
        "cold_c_tok_total": float(cold_c_tok),
        "baseline_c_tok_total": float(sum(baselines[q]["c_tok"].sum() for q in qids)),
        "warm_cache_hit_ratio": float(df_warm["cached_tokens"].sum() / max(1, df_warm["prompt_tokens"].sum())),
        "cold_cache_hit_ratio": float(cold_cached / max(1, cold_prompt)),
        "pooled_vs_baseline": pooled_boot,
        "per_query": per_query,
        "length_strata": len_strata,
    }
    cache_path.write_text(json.dumps(result, indent=2))
    return result


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    dev_qids = ["Q000", "Q007", "Q039"]
    val_qids = ["Q030", "Q031", "Q032"]

    async with SGLangClient(concurrency=32) as client:
        b_dev_cal = {q: await ensure_baseline(q, "D_cal", client=client) for q in dev_qids}
        b_dev_v = {q: await ensure_baseline(q, "V", client=client) for q in dev_qids}
        b_val_v = {q: await ensure_baseline(q, "V", client=client) for q in val_qids}

        res_dev_cal = await run_multi_predicate_kv_fork("dev_products", dev_qids, "products_sf1000", "D_cal", b_dev_cal, client)
        res_dev_v = await run_multi_predicate_kv_fork("dev_products", dev_qids, "products_sf1000", "V", b_dev_v, client)
        res_val_v = await run_multi_predicate_kv_fork("val_reviews", val_qids, "reviews_sf1000", "V", b_val_v, client)

    summary = {"dev_cal": res_dev_cal, "val_record": res_dev_v, "val_query": res_val_v}
    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op10 complete! Summary saved to {out_path}")
    for tag, r in summary.items():
        pb = r["pooled_vs_baseline"]
        print(
            f"\n=== {tag} ({r['group_name']}, n_docs={r['n_docs']} x k={r['k_branches']}) ===\n"
            f"  warm_wall={r['warm_wall_s']:.2f}s cold_wall={r['cold_wall_s']:.2f}s speedup={r['wall_speedup_warm_vs_cold']:.2f}x\n"
            f"  warm_cache_hit={r['warm_cache_hit_ratio']:.3f} cold_cache_hit={r['cold_cache_hit_ratio']:.3f}\n"
            f"  vs_baseline: dLoss={pb['delta_loss']:+.4f} CI={pb['delta_loss_ci95']} cost_ratio={pb['cost_ratio']:.3f} {pb['tolerance_verdicts']['primary']}"
        )


if __name__ == "__main__":
    asyncio.run(run_all())

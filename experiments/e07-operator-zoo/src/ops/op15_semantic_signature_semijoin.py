"""Operator 15: Semantic Signature Approximate Semi-Join Prefilter (Single-Join & Multi-Table D-chain/D-star)."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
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

OP_DIR = RUNS_DIR / "op15_semantic_signature_semijoin"

SYSTEM_BUILD_SIG = (
    "You are a database query optimizer building a compact NECESSARY-CONDITION SEMANTIC SIGNATURE Sigma_S "
    "summarizing the entire right-hand table S for a semantic join condition P(Left, Right).\n"
    "List ALL distinct categories/domains/attributes present in S that could possibly satisfy P(Left, s) for some s in S.\n"
    "Be comprehensive (avoid false negatives) yet concise (<= 180 words)."
)

SYSTEM_PROBE_SIG = (
    "You are a semi-join prefilter judge. Given a single Left record and a summary signature Sigma_S of ALL Right records in table S, "
    "decide whether there COULD EXIST at least one Right record in S matching this Left record under [Condition].\n"
    "Output ONLY a single letter:\n"
    "  Y = KEEP (could possibly match at least one record in S, or uncertain)\n"
    "  N = PRUNE (definitely cannot match ANY record described by Sigma_S)"
)


async def build_table_signature(
    qid: str, split: str, right_doc_ids: list[str], client: SGLangClient
) -> tuple[str, float]:
    cache_path = OP_DIR / f"sig_{qid}_{split}.json"
    if cache_path.exists():
        d = json.loads(cache_path.read_text())
        return d["signature"], float(d["c_tok"])

    q = load_queries()[qid]
    df_p = load_slice("products_sf100").set_index("doc_id")
    _, _, r_a, r_cols = extract_join_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])

    # Summarize S in chunks of 20 records then merge (handles any |S| cleanly within context)
    chunk_summaries = []
    total_c_tok = 0.0
    for i in range(0, len(right_doc_ids), 20):
        chunk = right_doc_ids[i : i + 20]
        snippets = [
            f"- [{idx+1}] {format_record_fields(r_cols, df_p.loc[d])[:220]}"
            for idx, d in enumerate(chunk)
        ]
        prompt = (
            f"[Join Condition]\n{cond}\n\n"
            f"[Right Table S Chunk ({len(chunk)} records, role={r_a})]\n"
            + "\n".join(snippets)
            + "\n\nSummarize ALL distinct value domains/categories in this chunk relevant to the Right side of [Join Condition]:"
        )
        resp = await client.chat(
            [{"role": "system", "content": SYSTEM_BUILD_SIG}, {"role": "user", "content": prompt}],
            max_tokens=220, temperature=0.0, enable_thinking=False, logprobs=False,
        )
        chunk_summaries.append(resp.content.strip())
        total_c_tok += resp.c_tok

    if len(chunk_summaries) == 1:
        sig = chunk_summaries[0]
    else:
        merge_prompt = (
            f"[Join Condition]\n{cond}\n\n"
            "[Chunk Summaries of Right Table S]\n"
            + "\n---\n".join(chunk_summaries)
            + "\n\nMerge into a single concise, comprehensive signature Sigma_S covering ALL right-side value domains:"
        )
        resp = await client.chat(
            [{"role": "system", "content": SYSTEM_BUILD_SIG}, {"role": "user", "content": merge_prompt}],
            max_tokens=250, temperature=0.0, enable_thinking=False, logprobs=False,
        )
        sig = resp.content.strip()
        total_c_tok += resp.c_tok

    cache_path.write_text(json.dumps({"qid": qid, "split": split, "n_right": len(right_doc_ids), "signature": sig, "c_tok": total_c_tok}, indent=2))
    return sig, total_c_tok


async def probe_left_with_signature(
    qid: str, split: str, left_doc_ids: list[str], sig: str, client: SGLangClient
) -> pd.DataFrame:
    cache_path = OP_DIR / f"probe_{qid}_{split}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    df_p = load_slice("products_sf100").set_index("doc_id")
    l_a, l_cols, _, _ = extract_join_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])

    shared_prefix = (
        f"[Join Condition]\n{cond}\n\n"
        f"[Right Table S Signature Sigma_S]\n{sig}\n\n"
    )
    msgs = []
    for d in left_doc_ids:
        prompt = (
            shared_prefix
            + f"[Left Record ({l_a})]\n{format_record_fields(l_cols, df_p.loc[d])}\n\n"
            + "[Task]\nCould this Left Record match AT LEAST ONE record in S summarized by Sigma_S?\n"
            + "Output ONLY Y (KEEP) or N (PRUNE)."
        )
        msgs.append([{"role": "system", "content": SYSTEM_PROBE_SIG}, {"role": "user", "content": prompt}])

    resps, _ = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for d, resp in zip(left_doc_ids, resps):
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, ["Y", "N"])
        rows.append({
            "left_doc_id": d,
            "p_keep_raw": probs["Y"] if mass > 0 else 0.5,
            "p_prune_raw": probs["N"] if mass > 0 else 0.5,
            "c_tok_probe": resp.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    return out_df


def evaluate_semijoin(
    df_base: pd.DataFrame,
    df_probe: pd.DataFrame,
    sig_build_c_tok: float,
    cal_prune: Any,
    rate_empty: float,
    tau_prune: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    p_empty_cal = apply_platt_calibrator(cal_prune, df_probe["p_prune_raw"].to_numpy(), default_rate=rate_empty)
    prune_map = {
        d: bool(pe >= tau_prune)
        for d, pe in zip(df_probe["left_doc_id"], p_empty_cal)
    }

    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = df_base["left_parent_asin"].to_numpy()

    is_pruned = np.array([prune_map[d] for d in df_base["left_doc_id"]], dtype=bool)
    p_op = np.where(is_pruned, 0, p_base)
    h_total = sig_build_c_tok + float(df_probe["c_tok_probe"].sum())
    c_op = (h_total / max(1, len(df_base))) + np.where(is_pruned, 0.0, c_base)

    # True empty-left rate
    left_has_pos = df_base.groupby("left_doc_id")["gold"].sum()
    y_empty = np.array([int(left_has_pos[d] == 0) for d in df_probe["left_doc_id"]], dtype=np.int64)

    boot = paired_cluster_bootstrap(y_true, p_op, p_base, c_op, c_base, clusters, l_fp, l_fn)
    return {
        "tau_prune": tau_prune,
        "left_prune_rate": float(np.mean(list(prune_map.values()))),
        "true_empty_left_rate": float(np.mean(y_empty)),
        "fn_caused_by_prune": int(np.sum(is_pruned & (y_true == 1))),
        "h_sig_build": sig_build_c_tok,
        "h_probe": float(df_probe["c_tok_probe"].sum()),
        "cal_prune_raw": calibration_metrics(y_empty, df_probe["p_prune_raw"].to_numpy()),
        "cal_prune_platt": calibration_metrics(y_empty, p_empty_cal),
        "boot": boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    dev_qids = ["Q063", "Q083"]
    val_qids = ["Q079", "Q082"]
    splits = load_splits()

    async with SGLangClient(concurrency=32) as client:
        baselines, sigs, probes = {}, {}, {}
        for qid in dev_qids:
            for sp in ["D_train", "D_cal", "V"]:
                baselines[(qid, sp)] = await ensure_baseline(qid, sp, client=client)
                docs = sorted(splits["doc_ids"]["products_sf100"][sp])
                sigs[(qid, sp)] = await build_table_signature(qid, sp, docs, client)
                probes[(qid, sp)] = await probe_left_with_signature(qid, sp, docs, sigs[(qid, sp)][0], client)
        for qid in val_qids:
            baselines[(qid, "V")] = await ensure_baseline(qid, "V", client=client)
            docs = sorted(splits["doc_ids"]["products_sf100"]["V"])
            sigs[(qid, "V")] = await build_table_signature(qid, "V", docs, client)
            probes[(qid, "V")] = await probe_left_with_signature(qid, "V", docs, sigs[(qid, "V")][0], client)

    # Fit calibrator on D_train for P(left has 0 matches | p_prune_raw)
    per_q_cal = {}
    pq_list, ye_list = [], []
    for qid in dev_qids:
        dfb = baselines[(qid, "D_train")]
        dfp = probes[(qid, "D_train")]
        lhp = dfb.groupby("left_doc_id")["gold"].sum()
        ye = np.array([int(lhp[d] == 0) for d in dfp["left_doc_id"]], dtype=np.int64)
        pr = dfp["p_prune_raw"].to_numpy()
        per_q_cal[qid] = (fit_platt_calibrator(pr, ye), float(np.mean(ye)))
        pq_list.append(pr); ye_list.append(ye)
    pool_cal = fit_platt_calibrator(np.concatenate(pq_list), np.concatenate(ye_list))
    pool_rate = float(np.mean(np.concatenate(ye_list)))

    taus = [0.50, 0.70, 0.85, 0.95]
    summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}, "val_query": {}}
    for qid in dev_qids:
        cal, rate = per_q_cal[qid]
        summary["dev_cal"][qid] = {
            sn: [evaluate_semijoin(baselines[(qid, "D_cal")], probes[(qid, "D_cal")], sigs[(qid, "D_cal")][1], cal, rate, t, lfp, lfn) for t in taus]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
        summary["val_record"][qid] = {
            sn: [evaluate_semijoin(baselines[(qid, "V")], probes[(qid, "V")], sigs[(qid, "V")][1], cal, rate, t, lfp, lfn) for t in [0.70, 0.85, 0.95]]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }
    for qid in val_qids:
        summary["val_query"][qid] = {
            sn: [evaluate_semijoin(baselines[(qid, "V")], probes[(qid, "V")], sigs[(qid, "V")][1], pool_cal, pool_rate, t, lfp, lfn) for t in [0.70, 0.85, 0.95]]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op15 complete! Summary saved to {out_path}")
    for sec, qlist in [("dev_cal", dev_qids), ("val_record", dev_qids), ("val_query", val_qids)]:
        for qid in qlist:
            print(f"\n=== {sec.upper()} {qid} (balanced) ===")
            for g in summary[sec][qid]["balanced"]:
                b = g["boot"]
                print(
                    f"  tau={g['tau_prune']:.2f} prune={g['left_prune_rate']:.2f} (true_empty={g['true_empty_left_rate']:.2f}) "
                    f"FN_prune={g['fn_caused_by_prune']} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f}"
                )


if __name__ == "__main__":
    asyncio.run(run_all())

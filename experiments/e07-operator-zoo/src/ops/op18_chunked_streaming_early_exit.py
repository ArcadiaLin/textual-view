"""Operator 18: Chunk-Ranked Streaming Early-Exit Operator (Reranker Chunk Ordering + Streaming Witness Early-Accept)."""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
    extract_filter_columns,
    format_record_fields,
    load_queries,
    load_slice,
)
from ..llm import SGLangClient, extract_label_probs_from_logprobs
from ..metrics import (
    LOSS_SCENARIOS,
    paired_cluster_bootstrap,
)
from ..reranker import score_bge_reranker
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op18_chunked_streaming_early_exit"

SYSTEM_CHUNK_WITNESS = (
    "You are a precise streaming document judge reading ONE chunk of a longer document.\n"
    "Output ONLY a single letter:\n"
    "  A = WITNESS FOUND (this chunk alone clearly proves the existential condition is TRUE)\n"
    "  B = CONTINUE (no definitive witness in this chunk; must read remaining chunks)"
)


def split_into_chunks(text: str, chunk_chars: int = 280) -> list[str]:
    if len(text) <= chunk_chars:
        return [text]
    sents = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text) if s.strip()]
    chunks: list[str] = []
    cur = ""
    for s in sents:
        if cur and len(cur) + len(s) + 1 > chunk_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip() if cur else s
    if cur:
        chunks.append(cur)
    return chunks if chunks else [text]


async def eval_chunked_streaming(
    qid: str,
    split: str,
    slice_name: str,
    df_base: pd.DataFrame,
    client: SGLangClient,
    chunk_chars: int = 280,
    tau_witness: float = 0.90,
) -> dict[str, Any]:
    cache_path = OP_DIR / f"stream_{qid}_{split}_c{chunk_chars}.parquet"
    q = load_queries()[qid]
    cols = extract_filter_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", q["filter"])
    df_s = load_slice(slice_name).set_index("doc_id")

    # Audit natural length & chunk counts (NO artificial padding!)
    doc_chunks: list[list[str]] = []
    char_lens: list[int] = []
    for r in df_base.itertuples(index=False):
        txt = format_record_fields(cols, df_s.loc[r.doc_id])
        char_lens.append(len(txt))
        doc_chunks.append(split_into_chunks(txt, chunk_chars=chunk_chars))

    n_multi = sum(1 for ch in doc_chunks if len(ch) >= 2)
    frac_multi = n_multi / max(1, len(doc_chunks))

    if cache_path.exists():
        df_res = pd.read_parquet(cache_path)
    else:
        # Rank chunks for multi-chunk documents using bge-reranker-v2-m3 (billed!)
        rr_pairs = []
        rr_map = []
        for idx, chs in enumerate(doc_chunks):
            if len(chs) >= 2:
                for c_i, ch in enumerate(chs):
                    rr_pairs.append((cond, ch))
                    rr_map.append((idx, c_i))

        ranked_order: dict[int, list[int]] = {}
        rr_cost_per_doc = np.zeros(len(df_base), dtype=np.float64)
        if rr_pairs:
            rr_out = score_bge_reranker(rr_pairs)
            scores_by_doc: dict[int, list[tuple[float, int]]] = {}
            for (d_idx, c_i), sc in zip(rr_map, rr_out["logits"]):
                scores_by_doc.setdefault(d_idx, []).append((float(sc), c_i))
                rr_cost_per_doc[d_idx] += rr_out["equiv_c_tok_per_item"]
            for d_idx, lst in scores_by_doc.items():
                lst.sort(reverse=True)
                ranked_order[d_idx] = [c_i for _, c_i in lst]

        # Test top-1 ranked chunk on multi-chunk docs; if witness found (>= tau_witness) early-accept, else fallback to full baseline!
        multi_idxs = [i for i, chs in enumerate(doc_chunks) if len(chs) >= 2]
        msgs = []
        for d_idx in multi_idxs:
            top_c = doc_chunks[d_idx][ranked_order[d_idx][0]]
            prompt = (
                f"[Condition]\n{cond}\n\n"
                f"[Top-Ranked Document Chunk 1/{len(doc_chunks[d_idx])}]\n{top_c}\n\n"
                "[Task]\nA = WITNESS FOUND (proves Condition is TRUE), B = CONTINUE (need full document).\n"
                "Output ONLY A or B."
            )
            msgs.append([{"role": "system", "content": SYSTEM_CHUNK_WITNESS}, {"role": "user", "content": prompt}])

        resps, _ = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False) if msgs else ([], 0.0)
        resp_map = dict(zip(multi_idxs, resps))

        rows = []
        for idx in range(len(df_base)):
            n_ch = len(doc_chunks[idx])
            if idx in resp_map:
                r = resp_map[idx]
                probs, mass, _ = extract_label_probs_from_logprobs(r.logprobs_content, ["A", "B"])
                p_wit = probs["A"] if mass > 0 else 0.0
                c_probe = r.c_tok
            else:
                p_wit = 0.0
                c_probe = 0.0
            rows.append({
                "row_idx": idx,
                "char_len": char_lens[idx],
                "n_chunks": n_ch,
                "p_witness_top1": p_wit,
                "c_tok_probe": c_probe,
                "c_tok_rerank": float(rr_cost_per_doc[idx]),
            })
        df_res = pd.DataFrame(rows)
        df_res.to_parquet(cache_path, index=False)

    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = df_base["parent_asin"].to_numpy()

    is_multi = df_res["n_chunks"].to_numpy() >= 2
    early_accept = is_multi & (df_res["p_witness_top1"].to_numpy() >= tau_witness)
    p_op = np.where(early_accept, 1, p_base)
    # Multi-chunk docs pay rerank + chunk1 probe + (if not early-accepted) full baseline; single-chunk docs go directly to baseline
    c_op = np.where(
        is_multi,
        df_res["c_tok_rerank"].to_numpy() + df_res["c_tok_probe"].to_numpy() + np.where(early_accept, 0.0, c_base),
        c_base,
    )

    boot = paired_cluster_bootstrap(y_true, p_op, p_base, c_op, c_base, clusters)
    # Also evaluate strictly on the multi-chunk subset to see if long docs alone benefit
    multi_boot = None
    if np.sum(is_multi) >= 20:
        multi_boot = paired_cluster_bootstrap(
            y_true[is_multi], p_op[is_multi], p_base[is_multi], c_op[is_multi], c_base[is_multi], clusters[is_multi]
        )

    return {
        "qid": qid,
        "split": split,
        "n_docs": len(df_base),
        "gold_pos": int(y_true.sum()),
        "mean_char_len": float(np.mean(char_lens)),
        "p90_char_len": float(np.quantile(char_lens, 0.90)),
        "frac_multi_chunk": frac_multi,
        "early_accept_rate": float(np.mean(early_accept)),
        "fp_in_early_accept": int(np.sum(early_accept & (y_true == 0))),
        "boot_all": boot,
        "boot_multi_only": multi_boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q015, Q014 (products), Q047 (reviews)
    # Val: Q006, Q020, Q024 (reviews)
    specs = {
        "Q015": "products_sf1000",
        "Q014": "products_sf1000",
        "Q047": "reviews_sf1000",
        "Q006": "reviews_sf1000",
        "Q020": "reviews_sf1000",
        "Q024": "reviews_sf1000",
    }
    summary: dict[str, Any] = {"dev_cal": {}, "val_record": {}, "val_query": {}}
    async with SGLangClient(concurrency=32) as client:
        for qid in ["Q015", "Q014", "Q047"]:
            b_cal = await ensure_baseline(qid, "D_cal", client=client)
            b_v = await ensure_baseline(qid, "V", client=client)
            summary["dev_cal"][qid] = await eval_chunked_streaming(qid, "D_cal", specs[qid], b_cal, client)
            summary["val_record"][qid] = await eval_chunked_streaming(qid, "V", specs[qid], b_v, client)
        for qid in ["Q006", "Q020", "Q024"]:
            b_v = await ensure_baseline(qid, "V", client=client)
            summary["val_query"][qid] = await eval_chunked_streaming(qid, "V", specs[qid], b_v, client)

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op18 complete! Summary saved to {out_path}")
    for sec in ["dev_cal", "val_record", "val_query"]:
        print(f"\n=== {sec.upper()} ===")
        for qid, r in summary[sec].items():
            b = r["boot_all"]
            print(
                f"  {qid} (pos={r['gold_pos']}): mean_len={r['mean_char_len']:.0f} multi={r['frac_multi_chunk']:.2f} "
                f"early_acc={r['early_accept_rate']:.3f} (FP={r['fp_in_early_accept']}) "
                f"dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost={b['cost_ratio']:.3f}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

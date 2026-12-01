"""Shared cached runner for Qwen3.5-9B itemwise Filter and pairwise Join baselines."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import (
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    build_filter_prompt,
    build_join_prompt,
    get_query_filter_labels,
    get_query_join_labels,
    load_queries,
    load_slice,
    parse_dataset_aliases,
    parse_verdict,
)
from .llm import SGLangClient, extract_label_probs_from_logprobs
from .splits import RUNS_DIR, load_splits

BASELINE_DIR = RUNS_DIR / "baselines"


def _query_kind_and_slices(q: dict[str, Any]) -> tuple[str, str, str | None]:
    ds = parse_dataset_aliases(q["datasets"])
    if len(ds) == 1:
        tbl = ds[0][1].lower()
        return "filter", ("products_sf1000" if "product" in tbl else "reviews_sf1000"), None
    else:
        t1 = ds[0][1].lower()
        t2 = ds[1][1].lower()
        if "product" in t1 and "product" in t2:
            return "join", "products_sf100", "products_sf100"
        elif "product" in t1 and "review" in t2:
            return "join", "products_sf100", "reviews_sf100_strat100"
        elif "review" in t1 and "review" in t2:
            return "join", "reviews_sf10", "reviews_sf10"
        else:
            raise ValueError(f"Unsupported join tables: {ds}")


async def ensure_baseline(
    qid: str,
    split: str,
    client: SGLangClient | None = None,
    use_cap2000_reviews: bool = True,
) -> pd.DataFrame:
    """Run or load cached Qwen3.5-9B baseline for (qid, split)."""
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = BASELINE_DIR / f"{qid}_{split}.parquet"
    meta_path = BASELINE_DIR / f"{qid}_{split}.meta.json"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    queries = load_queries()
    q = queries[qid]
    splits = load_splits()
    kind, s1, s2 = _query_kind_and_slices(q)

    own_client = client is None
    if own_client:
        client = SGLangClient()

    try:
        if kind == "filter":
            slice_key = "reviews_sf1000_cap2000" if (s1 == "reviews_sf1000" and use_cap2000_reviews) else s1
            doc_ids = splits["doc_ids"][slice_key][split]
            df_slice = load_slice(s1).set_index("doc_id")
            df_gold = get_query_filter_labels(qid, doc_ids)
            # Align order deterministically by doc_id
            df_gold = df_gold.sort_values("doc_id").reset_index(drop=True)
            messages_list = []
            for doc_id in df_gold["doc_id"]:
                row = df_slice.loc[doc_id]
                messages_list.append([
                    {"role": "system", "content": SYSTEM_PROMPT_FILTER},
                    {"role": "user", "content": build_filter_prompt(q, row)},
                ])
            t0 = time.perf_counter()
            resps, wall_s = await client.chat_batch(messages_list, max_tokens=16, temperature=0.0, enable_thinking=False)
            records = []
            for idx, (doc_id, y_gold, resp) in enumerate(zip(df_gold["doc_id"], df_gold["label"], resps)):
                pred = parse_verdict(resp.content)
                probs, mass, _ = extract_label_probs_from_logprobs(
                    resp.logprobs_content, ["TRUE", "FALSE"], search_after_tag="<answer>"
                )
                p_true = probs["TRUE"] if mass > 0 else (float(pred) if pred is not None else 0.5)
                row_meta = df_slice.loc[doc_id]
                records.append({
                    "query_id": qid,
                    "split": split,
                    "doc_id": doc_id,
                    "parent_asin": str(row_meta["parent_asin"]),
                    "gold": int(y_gold),
                    "pred": int(pred) if pred is not None else 0,
                    "parse_ok": pred is not None,
                    "p_true_raw": float(p_true),
                    "valid_mass": float(mass),
                    "prompt_tokens": resp.prompt_tokens,
                    "cached_tokens": resp.cached_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "c_tok": resp.c_tok,
                    "elapsed_s": resp.elapsed_s,
                    "raw_content": resp.content,
                })
            out_df = pd.DataFrame(records)
            out_df.to_parquet(cache_path, index=False)
            meta = {
                "query_id": qid,
                "split": split,
                "kind": "filter",
                "n_items": len(out_df),
                "wall_s": wall_s,
                "total_c_tok": float(out_df["c_tok"].sum()),
                "parse_fail_count": int((~out_df["parse_ok"]).sum()),
            }
            meta_path.write_text(json.dumps(meta, indent=2))
            return out_df

        else:
            assert s2 is not None
            l_ids = splits["doc_ids"][s1][split]
            r_ids = splits["doc_ids"][s2][split]
            df_l = load_slice(s1).set_index("doc_id")
            df_r = load_slice(s2).set_index("doc_id")
            df_gold = get_query_join_labels(qid, l_ids, r_ids)
            # Sort by left_doc_id then right_doc_id to maximize natural prefix KV cache reuse
            df_gold = df_gold.sort_values(["left_doc_id", "right_doc_id"]).reset_index(drop=True)

            messages_list = []
            for l_id, r_id in zip(df_gold["left_doc_id"], df_gold["right_doc_id"]):
                messages_list.append([
                    {"role": "system", "content": SYSTEM_PROMPT_JOIN},
                    {"role": "user", "content": build_join_prompt(q, df_l.loc[l_id], df_r.loc[r_id])},
                ])
            resps, wall_s = await client.chat_batch(messages_list, max_tokens=16, temperature=0.0, enable_thinking=False)
            records = []
            for l_id, r_id, y_gold, resp in zip(
                df_gold["left_doc_id"], df_gold["right_doc_id"], df_gold["label"], resps
            ):
                pred = parse_verdict(resp.content)
                probs, mass, _ = extract_label_probs_from_logprobs(
                    resp.logprobs_content, ["TRUE", "FALSE"], search_after_tag="<answer>"
                )
                p_true = probs["TRUE"] if mass > 0 else (float(pred) if pred is not None else 0.5)
                records.append({
                    "query_id": qid,
                    "split": split,
                    "left_doc_id": l_id,
                    "right_doc_id": r_id,
                    "left_parent_asin": str(df_l.loc[l_id]["parent_asin"]),
                    "right_parent_asin": str(df_r.loc[r_id]["parent_asin"]),
                    "is_diag": bool(l_id == r_id),
                    "gold": int(y_gold),
                    "pred": int(pred) if pred is not None else 0,
                    "parse_ok": pred is not None,
                    "p_true_raw": float(p_true),
                    "valid_mass": float(mass),
                    "prompt_tokens": resp.prompt_tokens,
                    "cached_tokens": resp.cached_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "c_tok": resp.c_tok,
                    "elapsed_s": resp.elapsed_s,
                    "raw_content": resp.content,
                })
            out_df = pd.DataFrame(records)
            out_df.to_parquet(cache_path, index=False)
            meta = {
                "query_id": qid,
                "split": split,
                "kind": "join",
                "n_items": len(out_df),
                "wall_s": wall_s,
                "total_c_tok": float(out_df["c_tok"].sum()),
                "parse_fail_count": int((~out_df["parse_ok"]).sum()),
            }
            meta_path.write_text(json.dumps(meta, indent=2))
            return out_df
    finally:
        if own_client:
            await client.aclose()


async def main(qids: list[str], splits_list: list[str]) -> None:
    async with SGLangClient() as client:
        for qid in qids:
            for sp in splits_list:
                df = await ensure_baseline(qid, sp, client=client)
                acc = (df["gold"] == df["pred"]).mean()
                print(
                    f"[baseline] {qid} {sp}: n={len(df)} pos={df['gold'].sum()} "
                    f"acc={acc:.4f} c_tok={df['c_tok'].sum():.0f} "
                    f"parse_fail={(~df['parse_ok']).sum()}"
                )


if __name__ == "__main__":
    import sys
    # Usage: python -m src.baseline Q063,Q064 D_train,D_cal,V
    qids = sys.argv[1].split(",")
    sps = sys.argv[2].split(",")
    asyncio.run(main(qids, sps))

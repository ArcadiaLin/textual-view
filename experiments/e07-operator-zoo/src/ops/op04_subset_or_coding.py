"""Operator 4: Subset OR-Coding Choice (Restricted Candidate under At-Most-One Match Premise)."""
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
from ..metrics import compute_binary_metrics
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op04_subset_or_coding"

SYSTEM_OR_CODE = (
    "You are a precise group-testing judge using binary subset OR-coding.\n"
    "Given an Anchor Left Record and numbered Right Candidates (1..k), you must determine for each subset S_j "
    "whether AT LEAST ONE candidate in S_j satisfies the condition with the Anchor Left Record.\n"
    "Output ONLY the single letter corresponding to the resulting bitstring (b3 b2 b1)."
)


def build_or_coding_prompt(q: dict, left_row: pd.Series, right_rows: list[pd.Series], k: int) -> tuple[str, list[str]]:
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    l_text = format_record_fields(l_cols, left_row, prefix=f"{l_alias}.")
    blocks = [
        f"=== Candidate #{i+1} ===\n{format_record_fields(r_cols, r, prefix=f'{r_alias}.')}"
        for i, r in enumerate(right_rows)
    ]
    if k == 7:
        subset_desc = (
            "S1 (bit1) = {1, 3, 5, 7}\n"
            "S2 (bit2) = {2, 3, 6, 7}\n"
            "S3 (bit3) = {4, 5, 6, 7}\n"
            "Map (bit3, bit2, bit1) to a single letter:\n"
            "A=000 (none), B=001 (#1), C=010 (#2), D=011 (#3), E=100 (#4), F=101 (#5), G=110 (#6), H=111 (#7)"
        )
        valid = ["A", "B", "C", "D", "E", "F", "G", "H"]
    elif k == 4:
        subset_desc = (
            "S1 (bit1) = {1, 3}\n"
            "S2 (bit2) = {2, 3}\n"
            "S3 (bit3) = {4}\n"
            "Map (bit3, bit2, bit1) to a single letter:\n"
            "A=000 (none), B=001 (#1), C=010 (#2), D=011 (#3), E=100 (#4), F=101, G=110, H=111"
        )
        valid = ["A", "B", "C", "D", "E", "F", "G", "H"]
    else:
        raise ValueError(f"Unsupported k={k}")

    prompt = (
        f"[Condition (Left={l_alias}, Right={r_alias})]\n{cond}\n\n"
        f"[Anchor Left Record ({l_alias})]\n{l_text}\n\n"
        + "\n\n".join(blocks)
        + f"\n\n[Subset OR-Coding Rules]\n{subset_desc}\n"
        f"Output ONLY a single letter from: {', '.join(valid)}."
    )
    return prompt, valid


def _parse_letter(text: str | None, valid: list[str]) -> str | None:
    if not text:
        return None
    s = text.strip().upper()
    vset = set(valid)
    for ch in valid:
        if s == ch or s.startswith(ch + " ") or s.startswith(ch + ".") or s.startswith(ch + ":") or s.startswith(ch + "="):
            return ch
    for ch in s:
        if ch in vset:
            return ch
    return None


def sample_controlled_blocks(
    df_base: pd.DataFrame, k: int, n_zero: int = 40, n_one: int = 40, n_multi: int = 30, seed: int = 20261130
) -> list[dict[str, Any]]:
    """Construct evaluator-controlled zero-match, single-match, and multi-match blocks (diagnostic mechanism test)."""
    rng = np.random.default_rng(seed + k)
    blocks = []
    # Group by anchor left_doc_id
    by_anchor = {}
    for l_id, sub in df_base.groupby("left_doc_id"):
        pos = sub[sub["gold"] == 1]["right_doc_id"].tolist()
        neg = sub[sub["gold"] == 0]["right_doc_id"].tolist()
        by_anchor[l_id] = (pos, neg)

    anchors = sorted(by_anchor.keys())
    # Zero blocks
    zero_candidates = [a for a in anchors if len(by_anchor[a][1]) >= k]
    for i in range(min(n_zero, len(zero_candidates) * 3)):
        a = zero_candidates[i % len(zero_candidates)]
        negs = rng.choice(by_anchor[a][1], size=k, replace=False).tolist()
        blocks.append({"block_type": "zero", "left_doc_id": a, "right_doc_ids": negs, "true_pos_indices": []})

    # Single-match blocks
    one_candidates = [a for a in anchors if len(by_anchor[a][0]) >= 1 and len(by_anchor[a][1]) >= k - 1]
    for i in range(min(n_one, len(one_candidates) * 5)):
        a = one_candidates[i % len(one_candidates)]
        p = str(rng.choice(by_anchor[a][0]))
        negs = rng.choice(by_anchor[a][1], size=k - 1, replace=False).tolist()
        pos_idx = int(rng.integers(0, k))
        chunk = negs[:pos_idx] + [p] + negs[pos_idx:]
        blocks.append({"block_type": "one", "left_doc_id": a, "right_doc_ids": chunk, "true_pos_indices": [pos_idx + 1]})

    # Multi-match blocks (>=2 matches, to test OR-collision failure!)
    multi_candidates = [a for a in anchors if len(by_anchor[a][0]) >= 2 and len(by_anchor[a][1]) >= k - 2]
    for i in range(min(n_multi, len(multi_candidates) * 5)):
        a = multi_candidates[i % len(multi_candidates)]
        ps = rng.choice(by_anchor[a][0], size=2, replace=False).tolist()
        negs = rng.choice(by_anchor[a][1], size=k - 2, replace=False).tolist()
        chunk = ps + negs
        rng.shuffle(chunk)
        p_idxs = sorted([idx + 1 for idx, d in enumerate(chunk) if d in ps])
        blocks.append({"block_type": "multi", "left_doc_id": a, "right_doc_ids": chunk, "true_pos_indices": p_idxs})

    return blocks


async def eval_or_coding(
    qid: str, split: str, k: int, right_slice_name: str, df_base: pd.DataFrame, client: SGLangClient
) -> dict[str, Any]:
    cache_path = OP_DIR / f"orcode_{qid}_{split}_k{k}.parquet"
    q = load_queries()[qid]
    df_l = load_slice("products_sf100").set_index("doc_id")
    df_r = load_slice(right_slice_name).set_index("doc_id")
    blocks = sample_controlled_blocks(df_base, k=k)

    if cache_path.exists():
        out_df = pd.read_parquet(cache_path)
    else:
        msgs = []
        valids = []
        for b in blocks:
            prompt, valid = build_or_coding_prompt(q, df_l.loc[b["left_doc_id"]], [df_r.loc[d] for d in b["right_doc_ids"]], k)
            valids.append(valid)
            msgs.append([
                {"role": "system", "content": SYSTEM_OR_CODE},
                {"role": "user", "content": prompt},
            ])
        resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
        letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": 7}
        rows = []
        for b, valid, resp in zip(blocks, valids, resps):
            lbl = _parse_letter(resp.content, valid)
            decoded_idx = letter_to_idx[lbl] if lbl in letter_to_idx else -1
            # Theoretical OR bitstring of true_pos_indices
            or_val = 0
            for idx1 in b["true_pos_indices"]:
                or_val |= idx1
            rows.append({
                "block_type": b["block_type"],
                "left_doc_id": b["left_doc_id"],
                "right_doc_ids_json": json.dumps(b["right_doc_ids"]),
                "true_pos_json": json.dumps(b["true_pos_indices"]),
                "theoretical_or_code": or_val,
                "pred_letter": lbl or "PARSE_FAIL",
                "decoded_idx": decoded_idx,
                "parse_ok": lbl is not None,
                "c_tok": resp.c_tok,
                "prompt_tokens": resp.prompt_tokens,
            })
        out_df = pd.DataFrame(rows)
        out_df.to_parquet(cache_path, index=False)

    # Compute accuracy by block_type + item-level metrics vs baseline
    bmap = {(r.left_doc_id, r.right_doc_id): (int(r.gold), int(r.pred), float(r.c_tok)) for r in df_base.itertuples(index=False)}
    by_type = {}
    for bt in ["zero", "one", "multi"]:
        sub = out_df[out_df["block_type"] == bt]
        if len(sub) == 0:
            continue
        exact = 0
        or_match = 0
        y_t, p_op, p_bs, c_op, c_bs = [], [], [], [], []
        for r in sub.itertuples(index=False):
            tpos = json.loads(r.true_pos_json)
            rids = json.loads(r.right_doc_ids_json)
            if bt == "zero" and r.decoded_idx == 0:
                exact += 1
            elif bt == "one" and r.decoded_idx == tpos[0]:
                exact += 1
            if r.decoded_idx == r.theoretical_or_code:
                or_match += 1
            for j, d in enumerate(rids):
                g, bp, bc = bmap[(r.left_doc_id, d)]
                y_t.append(g)
                p_bs.append(bp)
                p_op.append(1 if (r.decoded_idx == j + 1) else 0)
                c_op.append(r.c_tok / k)
                c_bs.append(bc)
        m_op = compute_binary_metrics(np.array(y_t), np.array(p_op))
        m_bs = compute_binary_metrics(np.array(y_t), np.array(p_bs))
        by_type[bt] = {
            "n_blocks": int(len(sub)),
            "exact_decode_acc": exact / len(sub),
            "theoretical_or_match_acc": or_match / len(sub),
            "parse_fail_rate": float((~sub["parse_ok"]).mean()),
            "item_metrics_op": m_op,
            "item_metrics_base": m_bs,
            "cost_ratio": float(sum(c_op) / max(1e-9, sum(c_bs))),
        }
    return {"qid": qid, "split": split, "k": k, "by_type": by_type}


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    async with SGLangClient(concurrency=32) as client:
        b_q63_cal = await ensure_baseline("Q063", "D_cal", client=client)
        b_q65_v = await ensure_baseline("Q065", "V", client=client)

        res = {
            "dev_Q063_k4": await eval_or_coding("Q063", "D_cal", 4, "products_sf100", b_q63_cal, client),
            "dev_Q063_k7": await eval_or_coding("Q063", "D_cal", 7, "products_sf100", b_q63_cal, client),
            "val_Q065_k4": await eval_or_coding("Q065", "V", 4, "reviews_sf100_strat100", b_q65_v, client),
            "val_Q065_k7": await eval_or_coding("Q065", "V", 7, "reviews_sf100_strat100", b_q65_v, client),
        }
    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Op04 complete! Summary saved to {out_path}")
    for name, d in res.items():
        print(f"\n=== {name} ===")
        for bt, m in d["by_type"].items():
            print(
                f"  {bt:5s} (n={m['n_blocks']:2d}): exact_acc={m['exact_decode_acc']:.3f} "
                f"or_match={m['theoretical_or_match_acc']:.3f} "
                f"item_loss_op={m['item_metrics_op']['loss']:.4f} item_loss_bs={m['item_metrics_base']['loss']:.4f} "
                f"cost_ratio={m['cost_ratio']:.3f}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

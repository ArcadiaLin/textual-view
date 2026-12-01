"""Operator 12: Speculative Verification Choice Operator (Draft + Batch Verifier + Adversarial Anchoring Audit)."""
from __future__ import annotations

import asyncio
import json
import string
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    build_filter_prompt,
    build_join_prompt,
    extract_filter_columns,
    extract_join_columns,
    format_record_fields,
    load_queries,
    load_slice,
    parse_verdict,
)
from ..llm import SGLangClient, extract_label_probs_from_logprobs
from ..metrics import (
    LOSS_SCENARIOS,
    compute_binary_metrics,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op12_speculative_verification"
LETTERS = list(string.ascii_uppercase[:8])

SYSTEM_SPEC_VERIFY = (
    "You are a rigorous verification auditor checking a batch of k draft TRUE/FALSE predictions.\n"
    "DO NOT blindly trust the draft predictions! Verify EACH item strictly against its fields.\n"
    "Output ONLY a single character:\n"
    "  0 = ALL draft predictions in the batch are CORRECT\n"
    "  A, B, C, ... = EXACTLY ONE draft prediction is WRONG (output its letter)\n"
    "  Z = TWO OR MORE draft predictions are WRONG"
)


def _parse_char(text: str | None, valid: list[str]) -> str | None:
    if not text:
        return None
    s = text.strip().upper()
    vset = set(valid)
    for ch in valid:
        if s == ch or s.startswith(ch + " ") or s.startswith(ch + ".") or s.startswith(ch + ":"):
            return ch
    for ch in s:
        if ch in vset:
            return ch
    return None


async def ensure_thinking_verifier_itemwise(
    qid: str,
    split: str,
    is_join: bool,
    df_base: pd.DataFrame,
    left_slice: str,
    right_slice: str | None,
    client: SGLangClient,
    max_items: int = 200,
) -> pd.DataFrame:
    """Run strong verifier Qwen3.5-9B (enable_thinking=True) itemwise on a fixed subset (cached, fully billed)."""
    cache_path = OP_DIR / f"think_itemwise_{qid}_{split}_n{max_items}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    sub = df_base.iloc[:max_items].copy().reset_index(drop=True)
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
            "row_idx": idx,
            "think_pred": int(pred) if pred is not None else int(sub.iloc[idx]["pred"]),
            "think_parse_ok": pred is not None,
            "think_c_tok": resp.c_tok,
            "think_completion_tokens": resp.completion_tokens,
        })
    out_df = pd.concat([sub, pd.DataFrame(rows)], axis=1)
    out_df.to_parquet(cache_path, index=False)
    return out_df


async def run_spec_batch_verify(
    qid: str,
    split: str,
    is_join: bool,
    k: int,
    df_sub: pd.DataFrame,
    left_slice: str,
    right_slice: str | None,
    client: SGLangClient,
    adversarial_flip: bool = False,
) -> dict[str, Any]:
    tag = "adv1" if adversarial_flip else "nat"
    cache_path = OP_DIR / f"spec_{tag}_{qid}_{split}_k{k}.parquet"

    q = load_queries()[qid]
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    df_l = load_slice(left_slice).set_index("doc_id")
    df_r = load_slice(right_slice).set_index("doc_id") if right_slice else None

    n = len(df_sub)
    groups = [list(range(i, min(n, i + k))) for i in range(0, n, k)]

    # Prepare draft labels (either natural Qwen3.5-9B non-thinking pred, or adversarial: flip exactly 1 item per batch!)
    draft_preds = df_sub["pred"].to_numpy(dtype=np.int64).copy()
    flipped_positions = {}
    if adversarial_flip:
        rng = np.random.default_rng(20261130 + k)
        for g_idx, g in enumerate(groups):
            # Flip 1 position where draft originally agreed with think_pred
            pos = int(rng.integers(0, len(g)))
            draft_preds[g[pos]] = 1 - draft_preds[g[pos]]
            flipped_positions[g_idx] = pos

    if cache_path.exists():
        df_v = pd.read_parquet(cache_path)
    else:
        msgs = []
        valids = []
        for g_idx, g in enumerate(groups):
            letters = LETTERS[: len(g)]
            valid = ["0"] + letters + ["Z"]
            valids.append(valid)
            blocks = []
            for lbl, ridx in zip(letters, g):
                r = df_sub.iloc[ridx]
                dp = "TRUE" if draft_preds[ridx] == 1 else "FALSE"
                if is_join:
                    l_a, l_c, r_a, r_c = extract_join_columns(q)
                    body = (
                        f"Left ({l_a}): {format_record_fields(l_c, df_l.loc[r['left_doc_id']])}\n"
                        f"Right ({r_a}): {format_record_fields(r_c, df_r.loc[r['right_doc_id']])}"
                    )
                else:
                    cols = extract_filter_columns(q)
                    body = format_record_fields(cols, df_l.loc[r["doc_id"]])
                blocks.append(f"=== Item {lbl} | DRAFT PREDICTION: {dp} ===\n{body}")
            prompt = (
                f"[Condition]\n{cond}\n\n"
                + "\n\n".join(blocks)
                + f"\n\n[Task]\nCheck all {len(g)} DRAFT PREDICTIONS against [Condition].\n"
                f"0 = All draft predictions are correct; {', '.join(letters)} = ONLY that item's draft is wrong; Z = 2 or more are wrong.\n"
                f"Output ONLY a single character from: {', '.join(valid)}."
            )
            msgs.append([{"role": "system", "content": SYSTEM_SPEC_VERIFY}, {"role": "user", "content": prompt}])

        # Use Qwen3.5-9B thinking=True as the strong batch verifier (strictly matching approved config)
        resps, _ = await client.chat_batch(msgs, max_tokens=1024, temperature=0.0, enable_thinking=True, logprobs=False)
        rows = []
        for g_idx, (g, valid, resp) in enumerate(zip(groups, valids, resps)):
            lbl = _parse_char(resp.content, valid)
            rows.append({
                "group_idx": g_idx,
                "indices_json": json.dumps(g),
                "pred_state": lbl or "PARSE_FAIL",
                "parse_ok": lbl is not None,
                "c_tok_verify": resp.c_tok,
                "completion_tokens": resp.completion_tokens,
            })
        df_v = pd.DataFrame(rows)
        df_v.to_parquet(cache_path, index=False)

    # Reconstruct closed-loop predictions & compare vs (a) itemwise strong thinking verifier, (b) itemwise small draft baseline
    y_true = df_sub["gold"].to_numpy(dtype=np.int64)
    p_think = df_sub["think_pred"].to_numpy(dtype=np.int64)
    p_draft = draft_preds
    c_think = df_sub["think_c_tok"].to_numpy(dtype=np.float64)
    c_draft = df_sub["c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_sub["left_parent_asin"] if is_join else df_sub["parent_asin"]).to_numpy()

    p_op = np.empty(n, dtype=np.int64)
    c_op = np.empty(n, dtype=np.float64)
    n_accept_all = 0
    n_flip_one = 0
    n_fallback = 0
    # Anchoring bias audit: among batches where at least 1 draft differs from p_think, how often does batch verifier say '0' (all correct)?
    n_has_err_batch = 0
    n_blind_accept_err_batch = 0

    for r in df_v.itertuples(index=False):
        g = json.loads(r.indices_json)
        k_act = len(g)
        n_err_in_batch = int(sum(p_draft[i] != p_think[i] for i in g))
        if n_err_in_batch >= 1:
            n_has_err_batch += 1
            if r.pred_state == "0":
                n_blind_accept_err_batch += 1

        c_v_per = r.c_tok_verify / max(1, k_act)
        if r.parse_ok and r.pred_state == "0":
            n_accept_all += 1
            for i in g:
                p_op[i] = p_draft[i]
                c_op[i] = c_draft[i] + c_v_per
        elif r.parse_ok and r.pred_state in LETTERS[:k_act]:
            n_flip_one += 1
            flip_pos = LETTERS.index(r.pred_state)
            for pos, i in enumerate(g):
                p_op[i] = (1 - p_draft[i]) if pos == flip_pos else p_draft[i]
                c_op[i] = c_draft[i] + c_v_per
        else:
            n_fallback += 1
            for i in g:
                p_op[i] = p_think[i]
                c_op[i] = c_draft[i] + c_v_per + c_think[i]

    boot_vs_think = paired_cluster_bootstrap(y_true, p_op, p_think, c_op, c_think, clusters)
    boot_vs_small = paired_cluster_bootstrap(y_true, p_op, df_sub["pred"].to_numpy(), c_op, c_draft, clusters)
    return {
        "qid": qid,
        "split": split,
        "k": k,
        "adversarial_flip": adversarial_flip,
        "n_items": n,
        "draft_err_vs_gold": float(np.mean(p_draft != y_true)),
        "think_err_vs_gold": float(np.mean(p_think != y_true)),
        "accept_all_rate": n_accept_all / max(1, len(df_v)),
        "flip_one_rate": n_flip_one / max(1, len(df_v)),
        "fallback_rate": n_fallback / max(1, len(df_v)),
        "anchoring_blind_accept_rate_on_err_batches": (
            n_blind_accept_err_batch / n_has_err_batch if n_has_err_batch > 0 else None
        ),
        "n_err_batches": n_has_err_batch,
        "boot_vs_think": boot_vs_think,
        "boot_vs_small": boot_vs_small,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q010 (Filter), Q063 (Join p x p)
    # Val: Q036 (Filter), Q066 (Join p x r)
    specs = {
        "Q010": (False, "products_sf1000", None),
        "Q063": (True, "products_sf100", "products_sf100"),
        "Q036": (False, "products_sf1000", None),
        "Q066": (True, "products_sf100", "reviews_sf100_strat100"),
    }
    summary: dict[str, Any] = {"dev_cal": {}, "dev_adversarial": {}, "val_query": {}}

    async with SGLangClient(concurrency=24) as client:
        for qid in ["Q010", "Q063"]:
            is_j, ls, rs = specs[qid]
            b_cal = await ensure_baseline(qid, "D_cal", client=client)
            df_t = await ensure_thinking_verifier_itemwise(qid, "D_cal", is_j, b_cal, ls, rs, client, max_items=200)
            summary["dev_cal"][qid] = [
                await run_spec_batch_verify(qid, "D_cal", is_j, k, df_t, ls, rs, client, adversarial_flip=False)
                for k in [2, 4, 8]
            ]
            summary["dev_adversarial"][qid] = await run_spec_batch_verify(
                qid, "D_cal", is_j, 4, df_t, ls, rs, client, adversarial_flip=True
            )

        for qid in ["Q036", "Q066"]:
            is_j, ls, rs = specs[qid]
            b_v = await ensure_baseline(qid, "V", client=client)
            df_t = await ensure_thinking_verifier_itemwise(qid, "V", is_j, b_v, ls, rs, client, max_items=200)
            summary["val_query"][qid] = [
                await run_spec_batch_verify(qid, "V", is_j, k, df_t, ls, rs, client, adversarial_flip=False)
                for k in [4, 8]
            ]

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op12 complete! Summary saved to {out_path}")
    for sec in ["dev_cal", "val_query"]:
        for qid, lst in summary[sec].items():
            print(f"\n=== {sec.upper()} {qid} ===")
            for r in lst:
                bt = r["boot_vs_think"]
                bs = r["boot_vs_small"]
                print(
                    f"  k={r['k']} acc0={r['accept_all_rate']:.2f} flip1={r['flip_one_rate']:.2f} fb={r['fallback_rate']:.2f} "
                    f"anchor_blind={r['anchoring_blind_accept_rate_on_err_batches']} "
                    f"vs_think: dLoss={bt['delta_loss']:+.4f} cost={bt['cost_ratio']:.3f} | "
                    f"vs_small: dLoss={bs['delta_loss']:+.4f} cost={bs['cost_ratio']:.3f}"
                )
    print("\n=== ADVERSARIAL 1-ERROR INJECTION (k=4) ===")
    for qid, r in summary["dev_adversarial"].items():
        print(f"  {qid}: blind_accept_rate={r['anchoring_blind_accept_rate_on_err_batches']} (n_err_batches={r['n_err_batches']})")


if __name__ == "__main__":
    asyncio.run(run_all())

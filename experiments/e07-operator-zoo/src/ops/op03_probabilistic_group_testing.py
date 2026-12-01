"""Operator 3: Probabilistic Group Testing Choice Operator (Count-Witness (k+2)-state & Binary-Split 4-state)."""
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
    PLACEHOLDER_RE,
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

OP_DIR = RUNS_DIR / "op03_probabilistic_group_testing"

# Single-character labels guaranteed to be 1 token: '0' for none, 'A'..'P' for unique witness 1..k, 'Z' for >=2 matches
WITNESS_LETTERS = list(string.ascii_uppercase[:16])  # A..P for k up to 16

SYSTEM_COUNT_WITNESS = (
    "You are a precise batch-screening judge evaluating whether candidates satisfy a condition.\n"
    "Rules:\n"
    "1. Rely strictly on the provided fields; examine EVERY candidate carefully.\n"
    "2. Output ONLY a single character:\n"
    "   0 = NONE of the candidates satisfy the condition (0 matches)\n"
    "   A, B, C, ... = EXACTLY ONE candidate satisfies the condition (output its letter)\n"
    "   Z = TWO OR MORE candidates satisfy the condition (>=2 matches)"
)

SYSTEM_BINSPLIT = (
    "You are a precise group-testing judge checking TWO halves (LEFT HALF and RIGHT HALF) of a candidate batch.\n"
    "Rules:\n"
    "1. Rely strictly on the provided fields.\n"
    "2. Output ONLY a single letter:\n"
    "   A = NEITHER half has any matching candidate\n"
    "   B = ONLY the LEFT HALF has at least one match\n"
    "   C = ONLY the RIGHT HALF has at least one match\n"
    "   D = BOTH halves have at least one match"
)


def _parse_char(text: str | None, valid: list[str]) -> str | None:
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


def build_filter_cw_prompt(q: dict, rows: list[pd.Series]) -> tuple[str, list[str]]:
    cols = extract_filter_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", q["filter"])
    k = len(rows)
    letters = WITNESS_LETTERS[:k]
    blocks = []
    for lbl, row in zip(letters, rows):
        blocks.append(f"=== Candidate {lbl} ===\n{format_record_fields(cols, row)}")
    valid = ["0"] + letters + ["Z"]
    prompt = (
        f"[Condition]\n{cond}\n\n"
        + "\n\n".join(blocks)
        + f"\n\n[Task]\nWhich candidates satisfy [Condition]?\n"
        f"0 = None match; {', '.join(letters)} = ONLY that single candidate matches; Z = 2 or more match.\n"
        f"Output ONLY a single character from: {', '.join(valid)}."
    )
    return prompt, valid


def build_join_cw_prompt(q: dict, left_row: pd.Series, right_rows: list[pd.Series]) -> tuple[str, list[str]]:
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    k = len(right_rows)
    letters = WITNESS_LETTERS[:k]
    l_text = format_record_fields(l_cols, left_row, prefix=f"{l_alias}.")
    blocks = []
    for lbl, rrow in zip(letters, right_rows):
        blocks.append(f"=== Candidate {lbl} ({r_alias}) ===\n{format_record_fields(r_cols, rrow, prefix=f'{r_alias}.')}")
    valid = ["0"] + letters + ["Z"]
    prompt = (
        f"[Condition (Left={l_alias}, Right={r_alias})]\n{cond}\n\n"
        f"[Anchor Left Record ({l_alias})]\n{l_text}\n\n"
        + "\n\n".join(blocks)
        + f"\n\n[Task]\nFor the Anchor Left Record paired with each Right Candidate (Left, Candidate):\n"
        f"0 = None match; {', '.join(letters)} = ONLY that single candidate matches; Z = 2 or more match.\n"
        f"Output ONLY a single character from: {', '.join(valid)}."
    )
    return prompt, valid


def build_join_binsplit_prompt(q: dict, left_row: pd.Series, right_rows: list[pd.Series]) -> str:
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    mid = len(right_rows) // 2
    l_text = format_record_fields(l_cols, left_row, prefix=f"{l_alias}.")
    left_blocks = [f"--- L{i+1} ---\n{format_record_fields(r_cols, r, prefix=f'{r_alias}.')}" for i, r in enumerate(right_rows[:mid])]
    right_blocks = [f"--- R{i+1} ---\n{format_record_fields(r_cols, r, prefix=f'{r_alias}.')}" for i, r in enumerate(right_rows[mid:])]
    return (
        f"[Condition (Left={l_alias}, Right={r_alias})]\n{cond}\n\n"
        f"[Anchor Left Record ({l_alias})]\n{l_text}\n\n"
        f"[LEFT HALF Candidates]\n" + "\n".join(left_blocks) + "\n\n"
        f"[RIGHT HALF Candidates]\n" + "\n".join(right_blocks) + "\n\n"
        "[Task]\nA = Neither half has a match; B = Only LEFT HALF has match(es); "
        "C = Only RIGHT HALF has match(es); D = BOTH halves have match(es).\n"
        "Output ONLY a single letter: A, B, C, or D."
    )


async def run_filter_cw(
    qid: str, split: str, k: int, df_base: pd.DataFrame, client: SGLangClient
) -> pd.DataFrame:
    cache_path = OP_DIR / f"cw_filter_{qid}_{split}_k{k}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    df_r = load_slice("reviews_sf1000").set_index("doc_id")
    doc_ids = df_base["doc_id"].tolist()

    groups = [doc_ids[i : i + k] for i in range(0, len(doc_ids), k)]
    msgs = []
    valids = []
    for g in groups:
        prompt, valid = build_filter_cw_prompt(q, [df_r.loc[d] for d in g])
        valids.append(valid)
        msgs.append([
            {"role": "system", "content": SYSTEM_COUNT_WITNESS},
            {"role": "user", "content": prompt},
        ])
    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for g_idx, (g, valid, resp) in enumerate(zip(groups, valids, resps)):
        lbl = _parse_char(resp.content, valid)
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, valid)
        w_probs = [probs[ch] for ch in valid[1:-1]]
        best_w_idx = int(np.argmax(w_probs)) if w_probs else -1
        best_w_prob = float(w_probs[best_w_idx]) if w_probs else 0.0
        rows.append({
            "group_idx": g_idx,
            "k_actual": len(g),
            "doc_ids_json": json.dumps(g),
            "pred_state": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "q_zero": float(probs["0"]),
            "q_multi": float(probs["Z"]),
            "best_w_idx": best_w_idx,
            "best_w_prob": best_w_prob,
            "valid_mass": float(mass),
            "c_tok": resp.c_tok,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    return out_df


async def run_join_cw(
    qid: str, split: str, k: int, df_base: pd.DataFrame, right_slice_name: str, client: SGLangClient
) -> pd.DataFrame:
    cache_path = OP_DIR / f"cw_join_{qid}_{split}_k{k}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    df_l = load_slice("products_sf100").set_index("doc_id")
    df_r = load_slice(right_slice_name).set_index("doc_id")

    # Group by left_doc_id (anchor), chunk right_doc_id into batches of size k
    groups = []
    msgs = []
    valids = []
    for l_id, sub in df_base.groupby("left_doc_id", sort=True):
        r_ids = sub["right_doc_id"].tolist()
        for i in range(0, len(r_ids), k):
            chunk = r_ids[i : i + k]
            groups.append((l_id, chunk))
            prompt, valid = build_join_cw_prompt(q, df_l.loc[l_id], [df_r.loc[d] for d in chunk])
            valids.append(valid)
            msgs.append([
                {"role": "system", "content": SYSTEM_COUNT_WITNESS},
                {"role": "user", "content": prompt},
            ])
    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for g_idx, ((l_id, chunk), valid, resp) in enumerate(zip(groups, valids, resps)):
        lbl = _parse_char(resp.content, valid)
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, valid)
        w_probs = [probs[ch] for ch in valid[1:-1]]
        best_w_idx = int(np.argmax(w_probs)) if w_probs else -1
        best_w_prob = float(w_probs[best_w_idx]) if w_probs else 0.0
        rows.append({
            "group_idx": g_idx,
            "left_doc_id": l_id,
            "k_actual": len(chunk),
            "right_doc_ids_json": json.dumps(chunk),
            "pred_state": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "q_zero": float(probs["0"]),
            "q_multi": float(probs["Z"]),
            "best_w_idx": best_w_idx,
            "best_w_prob": best_w_prob,
            "valid_mass": float(mass),
            "c_tok": resp.c_tok,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    return out_df


async def run_join_binsplit_k8(
    qid: str, split: str, df_base: pd.DataFrame, right_slice_name: str, client: SGLangClient
) -> pd.DataFrame:
    """One-level binary split (k=8 -> 4+4) to measure half-zone pruning vs count-witness."""
    cache_path = OP_DIR / f"binsplit_join_{qid}_{split}_k8.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    df_l = load_slice("products_sf100").set_index("doc_id")
    df_r = load_slice(right_slice_name).set_index("doc_id")
    groups = []
    msgs = []
    for l_id, sub in df_base.groupby("left_doc_id", sort=True):
        r_ids = sub["right_doc_id"].tolist()
        for i in range(0, len(r_ids), 8):
            chunk = r_ids[i : i + 8]
            groups.append((l_id, chunk))
            prompt = build_join_binsplit_prompt(q, df_l.loc[l_id], [df_r.loc[d] for d in chunk])
            msgs.append([
                {"role": "system", "content": SYSTEM_BINSPLIT},
                {"role": "user", "content": prompt},
            ])
    resps, _ = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for (l_id, chunk), resp in zip(groups, resps):
        lbl = _parse_char(resp.content, ["A", "B", "C", "D"])
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, ["A", "B", "C", "D"])
        rows.append({
            "left_doc_id": l_id,
            "right_doc_ids_json": json.dumps(chunk),
            "pred_state": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "q_none": probs["A"],
            "q_left": probs["B"],
            "q_right": probs["C"],
            "q_both": probs["D"],
            "c_tok": resp.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    return out_df


def evaluate_cw(
    df_base: pd.DataFrame,
    df_cw: pd.DataFrame,
    is_join: bool,
    cal_zero: Any,
    rate_zero: float,
    tau_zero: float,
    tau_one: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    """Closed-loop Count-Witness policy:
    - If calibrated P(all-zero) >= tau_zero: commit all 0s in block
    - Else if pred_state is single witness letter AND best_w_prob >= tau_one: commit that single witness=1, rest=0
    - Else: split/fallback every item in the block to itemwise baseline!
    """
    if is_join:
        bmap = {
            (r.left_doc_id, r.right_doc_id): (int(r.gold), int(r.pred), float(r.c_tok), str(r.left_parent_asin))
            for r in df_base.itertuples(index=False)
        }
    else:
        bmap = {
            r.doc_id: (int(r.gold), int(r.pred), float(r.c_tok), str(r.parent_asin))
            for r in df_base.itertuples(index=False)
        }

    q_zero_raw = df_cw["q_zero"].to_numpy(dtype=np.float64)
    p_zero_cal = apply_platt_calibrator(cal_zero, q_zero_raw, default_rate=rate_zero)

    y_true, p_op, p_bs, c_op, c_bs, cl = [], [], [], [], [], []
    n_zero_commit = 0
    n_one_commit = 0
    n_fallback = 0
    true_all_zero_flags = []
    fn_in_zero_commit = 0

    for idx, r in enumerate(df_cw.itertuples(index=False)):
        items = json.loads(r.right_doc_ids_json if is_join else r.doc_ids_json)
        k_act = len(items)
        keys = [(r.left_doc_id, d) for d in items] if is_join else items
        golds = [bmap[k][0] for k in keys]
        true_all_zero_flags.append(int(sum(golds) == 0))

        pz = float(p_zero_cal[idx])
        is_single_letter = r.pred_state in WITNESS_LETTERS[:k_act]

        if r.parse_ok and pz >= tau_zero:
            action = "ZERO"
            n_zero_commit += 1
            fn_in_zero_commit += sum(golds)
        elif r.parse_ok and is_single_letter and r.best_w_prob >= tau_one:
            action = "ONE"
            n_one_commit += 1
        else:
            action = "FALLBACK"
            n_fallback += 1

        c_front_per_item = r.c_tok / max(1, k_act)
        for j, k in enumerate(keys):
            g, bp, bc, pasin = bmap[k]
            y_true.append(g)
            p_bs.append(bp)
            c_bs.append(bc)
            cl.append(pasin)
            if action == "ZERO":
                p_op.append(0)
                c_op.append(c_front_per_item)
            elif action == "ONE":
                p_op.append(1 if j == r.best_w_idx else 0)
                c_op.append(c_front_per_item)
            else:
                p_op.append(bp)
                c_op.append(c_front_per_item + bc)

    y_arr = np.array(y_true)
    pop_arr = np.array(p_op)
    pbs_arr = np.array(p_bs)
    boot = paired_cluster_bootstrap(
        y_arr, pop_arr, pbs_arr, np.array(c_op), np.array(c_bs), np.array(cl), l_fp=l_fp, l_fn=l_fn
    )
    m_op = compute_binary_metrics(y_arr, pop_arr, l_fp, l_fn)
    m_bs = compute_binary_metrics(y_arr, pbs_arr, l_fp, l_fn)
    n_blk = len(df_cw)
    return {
        "tau_zero": tau_zero,
        "tau_one": tau_one,
        "n_blocks": n_blk,
        "zero_commit_rate": n_zero_commit / max(1, n_blk),
        "one_commit_rate": n_one_commit / max(1, n_blk),
        "fallback_rate": n_fallback / max(1, n_blk),
        "fn_in_zero_commit": int(fn_in_zero_commit),
        "true_all_zero_rate": float(np.mean(true_all_zero_flags)),
        "zero_cal_raw": calibration_metrics(np.array(true_all_zero_flags), q_zero_raw),
        "zero_cal_platt": calibration_metrics(np.array(true_all_zero_flags), p_zero_cal),
        "metrics_op": m_op,
        "metrics_base": m_bs,
        "boot": boot,
    }


def fit_zero_calibrator(df_base: pd.DataFrame, df_cw: pd.DataFrame, is_join: bool) -> tuple[Any, float]:
    if is_join:
        gmap = {(r.left_doc_id, r.right_doc_id): int(r.gold) for r in df_base.itertuples(index=False)}
    else:
        gmap = {r.doc_id: int(r.gold) for r in df_base.itertuples(index=False)}
    y_zero = []
    for r in df_cw.itertuples(index=False):
        items = json.loads(r.right_doc_ids_json if is_join else r.doc_ids_json)
        keys = [(r.left_doc_id, d) for d in items] if is_join else items
        y_zero.append(int(sum(gmap[k] for k in keys) == 0))
    y_arr = np.array(y_zero, dtype=np.int64)
    return fit_platt_calibrator(df_cw["q_zero"].to_numpy(), y_arr), float(np.mean(y_arr))


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    ks = [2, 4, 8, 16]
    # Dev tasks: Filter Q022, Q023; Join Q063 (sparse), Q064 (dense boundary)
    # Val tasks: Filter Q024; Join Q065 (p x r), Q079 (p x p)
    async with SGLangClient(concurrency=32) as client:
        baselines: dict[tuple[str, str], pd.DataFrame] = {}
        for qid in ["Q022", "Q023", "Q063", "Q064"]:
            for sp in ["D_train", "D_cal", "V"]:
                baselines[(qid, sp)] = await ensure_baseline(qid, sp, client=client)
        for qid in ["Q024", "Q065", "Q079"]:
            baselines[(qid, "V")] = await ensure_baseline(qid, "V", client=client)

        cw_results: dict[tuple[str, str, int], pd.DataFrame] = {}
        for qid in ["Q022", "Q023"]:
            for sp in ["D_train", "D_cal", "V"]:
                for k in ks:
                    cw_results[(qid, sp, k)] = await run_filter_cw(qid, sp, k, baselines[(qid, sp)], client)
        for qid in ["Q063", "Q064"]:
            for sp in ["D_train", "D_cal", "V"]:
                for k in ks:
                    cw_results[(qid, sp, k)] = await run_join_cw(qid, sp, k, baselines[(qid, sp)], "products_sf100", client)

        for k in [4, 8]:
            cw_results[("Q024", "V", k)] = await run_filter_cw("Q024", "V", k, baselines[("Q024", "V")], client)
            cw_results[("Q065", "V", k)] = await run_join_cw("Q065", "V", k, baselines[("Q065", "V")], "reviews_sf100_strat100", client)
            cw_results[("Q079", "V", k)] = await run_join_cw("Q079", "V", k, baselines[("Q079", "V")], "products_sf100", client)

        # Binary split comparison at k=8 on Q063 D_cal & Q079 V
        bs_q63 = await run_join_binsplit_k8("Q063", "D_cal", baselines[("Q063", "D_cal")], "products_sf100", client)
        bs_q79 = await run_join_binsplit_k8("Q079", "V", baselines[("Q079", "V")], "products_sf100", client)

    summary: dict[str, Any] = {"dev_grid": {}, "val_record": {}, "val_query": {}, "binsplit_k8": {}}

    # Fit per-(task_kind, k) zero calibrators on D_train
    cals_filter: dict[int, tuple[Any, float]] = {}
    cals_join: dict[int, tuple[Any, float]] = {}
    for k in ks:
        # Pool Q022 + Q023 D_train for filter calibrator
        q_list, y_list = [], []
        for qid in ["Q022", "Q023"]:
            dfb = baselines[(qid, "D_train")]
            dfcw = cw_results[(qid, "D_train", k)]
            gmap = {r.doc_id: int(r.gold) for r in dfb.itertuples(index=False)}
            for r in dfcw.itertuples(index=False):
                items = json.loads(r.doc_ids_json)
                q_list.append(r.q_zero)
                y_list.append(int(sum(gmap[d] for d in items) == 0))
        cals_filter[k] = (fit_platt_calibrator(np.array(q_list), np.array(y_list)), float(np.mean(y_list)))

        # Q063 D_train for sparse join calibrator
        cals_join[k] = fit_zero_calibrator(baselines[("Q063", "D_train")], cw_results[("Q063", "D_train", k)], True)

    taus = [(0.50, 0.50), (0.85, 0.85), (0.95, 0.95), (0.99, 0.99)]

    # Evaluate Dev D_cal grid across k and tau
    for qid, is_j in [("Q022", False), ("Q023", False), ("Q063", True), ("Q064", True)]:
        summary["dev_grid"][qid] = {}
        for k in ks:
            cal, rate = cals_join[k] if is_j else cals_filter[k]
            summary["dev_grid"][qid][f"k={k}"] = {
                sn: [
                    evaluate_cw(baselines[(qid, "D_cal")], cw_results[(qid, "D_cal", k)], is_j, cal, rate, tz, t1, lfp, lfn)
                    for tz, t1 in taus
                ]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            }

    # Evaluate V-record (Q022, Q023, Q063, Q064 on V at k=4, 8, tau=0.95)
    for qid, is_j in [("Q022", False), ("Q023", False), ("Q063", True), ("Q064", True)]:
        summary["val_record"][qid] = {}
        for k in [4, 8]:
            cal, rate = cals_join[k] if is_j else cals_filter[k]
            summary["val_record"][qid][f"k={k}"] = {
                sn: [
                    evaluate_cw(baselines[(qid, "V")], cw_results[(qid, "V", k)], is_j, cal, rate, tz, t1, lfp, lfn)
                    for tz, t1 in [(0.85, 0.85), (0.95, 0.95)]
                ]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            }

    # Evaluate V-query (Q024, Q065, Q079 on V at k=4, 8)
    for qid, is_j in [("Q024", False), ("Q065", True), ("Q079", True)]:
        summary["val_query"][qid] = {}
        for k in [4, 8]:
            cal, rate = cals_join[k] if is_j else cals_filter[k]
            summary["val_query"][qid][f"k={k}"] = {
                sn: [
                    evaluate_cw(baselines[(qid, "V")], cw_results[(qid, "V", k)], is_j, cal, rate, tz, t1, lfp, lfn)
                    for tz, t1 in [(0.85, 0.85), (0.95, 0.95)]
                ]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            }

    # Summarize binary split k=8
    for tag, df_b, df_bs in [("Q063_D_cal", baselines[("Q063", "D_cal")], bs_q63), ("Q079_V", baselines[("Q079", "V")], bs_q79)]:
        bmap = {(r.left_doc_id, r.right_doc_id): (int(r.gold), int(r.pred), float(r.c_tok), str(r.left_parent_asin)) for r in df_b.itertuples(index=False)}
        y_t, p_op, p_bs, c_op, c_bs, cl = [], [], [], [], [], []
        for r in df_bs.itertuples(index=False):
            chunk = json.loads(r.right_doc_ids_json)
            mid = len(chunk) // 2
            c_front = r.c_tok / len(chunk)
            for idx, d in enumerate(chunk):
                g, bp, bc, pasin = bmap[(r.left_doc_id, d)]
                y_t.append(g); p_bs.append(bp); c_bs.append(bc); cl.append(pasin)
                if r.pred_state == "A" and r.q_none >= 0.90:
                    p_op.append(0); c_op.append(c_front)
                elif r.pred_state == "B" and idx >= mid:
                    p_op.append(0); c_op.append(c_front)
                elif r.pred_state == "C" and idx < mid:
                    p_op.append(0); c_op.append(c_front)
                else:
                    p_op.append(bp); c_op.append(c_front + bc)
        summary["binsplit_k8"][tag] = paired_cluster_bootstrap(
            np.array(y_t), np.array(p_op), np.array(p_bs), np.array(c_op), np.array(c_bs), np.array(cl)
        )

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op03 complete! Summary saved to {out_path}")
    for qid in ["Q022", "Q023", "Q063", "Q064"]:
        print(f"\n=== DEV D_cal {qid} (balanced, tau=0.95) ===")
        for k in ks:
            g = summary["dev_grid"][qid][f"k={k}"]["balanced"][2]  # tau=0.95
            b = g["boot"]
            print(
                f"  k={k:2d} zero={g['zero_commit_rate']:.2f} one={g['one_commit_rate']:.2f} fb={g['fallback_rate']:.2f} "
                f"FN_zero={g['fn_in_zero_commit']} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} "
                f"cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}"
            )
    for qid in ["Q024", "Q065", "Q079"]:
        print(f"\n=== VAL-QUERY {qid} (V, balanced) ===")
        for k in [4, 8]:
            for g in summary["val_query"][qid][f"k={k}"]["balanced"]:
                b = g["boot"]
                print(
                    f"  k={k} tau={g['tau_zero']:.2f} zero={g['zero_commit_rate']:.2f} one={g['one_commit_rate']:.2f} fb={g['fallback_rate']:.2f} "
                    f"dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}"
                )


if __name__ == "__main__":
    asyncio.run(run_all())

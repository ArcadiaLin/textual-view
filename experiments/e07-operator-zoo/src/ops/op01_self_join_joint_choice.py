"""Operator 1: Self-Join Joint State Choice Operator (4-state {00, 10, 01, 11}) vs Pairwise & Shared-Input Two-Branch."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
    PLACEHOLDER_RE,
    SYSTEM_PROMPT_JOIN,
    extract_join_columns,
    format_record_fields,
    get_query_join_labels,
    load_queries,
    load_slice,
    parse_verdict,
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

OP_DIR = RUNS_DIR / "op01_self_join_joint_choice"

SYSTEM_PROMPT_JOINT_4STATE = (
    "You are a precise semantic-join judge evaluating an ordered relationship in BOTH directions "
    "between two records (Record 1 and Record 2).\n\n"
    "Rules:\n"
    "1. Rely strictly on the provided fields; do not assume unsupported facts.\n"
    "2. Evaluate both directions carefully:\n"
    "   - Forward (1 -> 2): Record 1 is Left, Record 2 is Right.\n"
    "   - Reverse (2 -> 1): Record 2 is Left, Record 1 is Right.\n"
    "3. Output ONLY a single letter:\n"
    "   A = Neither direction satisfies the condition (00)\n"
    "   B = ONLY Forward (1 -> 2) satisfies the condition (10)\n"
    "   C = ONLY Reverse (2 -> 1) satisfies the condition (01)\n"
    "   D = BOTH directions satisfy the condition (11)"
)


def build_joint_4state_prompt(q: dict, row1: pd.Series, row2: pd.Series) -> str:
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    # Self-join: union of columns used by either side (preserving order)
    cols = list(dict.fromkeys(l_cols + r_cols))
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    r1_text = format_record_fields(cols, row1)
    r2_text = format_record_fields(cols, row2)
    return (
        f"[Condition (Left={l_alias}, Right={r_alias})]\n{cond}\n\n"
        f"[Record 1]\n{r1_text}\n\n"
        f"[Record 2]\n{r2_text}\n\n"
        "[Task]\nWhich directions satisfy [Condition]?\n"
        "A = Neither (00)\n"
        "B = Only (Left=Record 1, Right=Record 2) (10)\n"
        "C = Only (Left=Record 2, Right=Record 1) (01)\n"
        "D = Both directions (11)\n"
        "Output ONLY a single letter: A, B, C, or D."
    )


def build_shared_prefix_branch_prompts(q: dict, row1: pd.Series, row2: pd.Series) -> tuple[str, str]:
    """Two prompts sharing the exact same prefix (Condition + Record 1 + Record 2), differing only in direction suffix."""
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cols = list(dict.fromkeys(l_cols + r_cols))
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    r1_text = format_record_fields(cols, row1)
    r2_text = format_record_fields(cols, row2)
    shared_prefix = (
        f"[Condition (Left={l_alias}, Right={r_alias})]\n{cond}\n\n"
        f"[Record 1]\n{r1_text}\n\n"
        f"[Record 2]\n{r2_text}\n\n"
    )
    fwd = (
        shared_prefix
        + f"[Task]\nDoes (Left=Record 1 as {l_alias}, Right=Record 2 as {r_alias}) satisfy [Condition]?\n"
        "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
    )
    rev = (
        shared_prefix
        + f"[Task]\nDoes (Left=Record 2 as {l_alias}, Right=Record 1 as {r_alias}) satisfy [Condition]?\n"
        "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
    )
    return fwd, rev


def parse_abcd(text: str | None) -> str | None:
    if not text:
        return None
    s = text.strip().upper()
    for ch in ("A", "B", "C", "D"):
        if s == ch or s.startswith(ch + " ") or s.startswith(ch + ".") or s.startswith(ch + ":") or s.startswith(ch + "="):
            return ch
    for ch in s:
        if ch in ("A", "B", "C", "D"):
            return ch
    return None


async def run_joint_4state(qid: str, split: str, client: SGLangClient) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"joint4_{qid}_{split}.parquet"
    meta_path = OP_DIR / f"joint4_{qid}_{split}.meta.json"
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return pd.read_parquet(cache_path), float(meta["wall_s"])

    queries = load_queries()
    q = queries[qid]
    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")

    # Build unordered non-diagonal pairs (i < j)
    pairs = []
    messages_list = []
    for i in range(len(doc_ids)):
        for j in range(i + 1, len(doc_ids)):
            d1, d2 = doc_ids[i], doc_ids[j]
            pairs.append((d1, d2))
            prompt = build_joint_4state_prompt(q, df_p.loc[d1], df_p.loc[d2])
            messages_list.append([
                {"role": "system", "content": SYSTEM_PROMPT_JOINT_4STATE},
                {"role": "user", "content": prompt},
            ])

    resps, wall_s = await client.chat_batch(messages_list, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for (d1, d2), resp in zip(pairs, resps):
        lbl = parse_abcd(resp.content)
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, ["A", "B", "C", "D"])
        q00, q10, q01, q11 = probs["A"], probs["B"], probs["C"], probs["D"]
        p_fwd = q10 + q11
        p_rev = q01 + q11
        # Text length feature (characters of rendered fields)
        l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
        cols = list(dict.fromkeys(l_cols + r_cols))
        len_chars = len(format_record_fields(cols, df_p.loc[d1])) + len(format_record_fields(cols, df_p.loc[d2]))
        rows.append({
            "doc1": d1,
            "doc2": d2,
            "pred_state": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "q00": q00,
            "q10": q10,
            "q01": q01,
            "q11": q11,
            "p_fwd_raw": p_fwd,
            "p_rev_raw": p_rev,
            "valid_mass": mass,
            "len_chars": len_chars,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
            "c_tok": resp.c_tok,
            "elapsed_s": resp.elapsed_s,
            "raw_content": resp.content,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"qid": qid, "split": split, "n_unordered": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


async def run_shared_two_branch(qid: str, split: str, client: SGLangClient) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"shared2b_{qid}_{split}.parquet"
    meta_path = OP_DIR / f"shared2b_{qid}_{split}.meta.json"
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return pd.read_parquet(cache_path), float(meta["wall_s"])

    queries = load_queries()
    q = queries[qid]
    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")

    # Send fwd first then rev immediately in pairs so KV cache hits the shared prefix
    pairs = []
    fwd_msgs = []
    rev_msgs = []
    for i in range(len(doc_ids)):
        for j in range(i + 1, len(doc_ids)):
            d1, d2 = doc_ids[i], doc_ids[j]
            pairs.append((d1, d2))
            fwd_p, rev_p = build_shared_prefix_branch_prompts(q, df_p.loc[d1], df_p.loc[d2])
            fwd_msgs.append([
                {"role": "system", "content": SYSTEM_PROMPT_JOIN},
                {"role": "user", "content": fwd_p},
            ])
            rev_msgs.append([
                {"role": "system", "content": SYSTEM_PROMPT_JOIN},
                {"role": "user", "content": rev_p},
            ])

    # Run fwd batch then rev batch (with 850k KV cache tokens, all prefixes stay hot in radix cache)
    t0 = time.perf_counter()
    resps_fwd, _ = await client.chat_batch(fwd_msgs, max_tokens=16, temperature=0.0, enable_thinking=False)
    resps_rev, _ = await client.chat_batch(rev_msgs, max_tokens=16, temperature=0.0, enable_thinking=False)
    wall_s = time.perf_counter() - t0

    rows = []
    for (d1, d2), rf, rr in zip(pairs, resps_fwd, resps_rev):
        pf = parse_verdict(rf.content)
        pr = parse_verdict(rr.content)
        probs_f, mf, _ = extract_label_probs_from_logprobs(rf.logprobs_content, ["TRUE", "FALSE"], "<answer>")
        probs_r, mr, _ = extract_label_probs_from_logprobs(rr.logprobs_content, ["TRUE", "FALSE"], "<answer>")
        rows.append({
            "doc1": d1,
            "doc2": d2,
            "pred_fwd": int(pf) if pf is not None else 0,
            "pred_rev": int(pr) if pr is not None else 0,
            "parse_ok_fwd": pf is not None,
            "parse_ok_rev": pr is not None,
            "p_fwd_raw": probs_f["TRUE"] if mf > 0 else (float(pf) if pf is not None else 0.5),
            "p_rev_raw": probs_r["TRUE"] if mr > 0 else (float(pr) if pr is not None else 0.5),
            "c_tok_fwd": rf.c_tok,
            "c_tok_rev": rr.c_tok,
            "prompt_tokens_fwd": rf.prompt_tokens,
            "cached_tokens_fwd": rf.cached_tokens,
            "prompt_tokens_rev": rr.prompt_tokens,
            "cached_tokens_rev": rr.cached_tokens,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"qid": qid, "split": split, "n_unordered": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


def expand_joint_to_ordered(
    df_base: pd.DataFrame,
    df_joint: pd.DataFrame,
) -> pd.DataFrame:
    """Align joint 4-state unordered outputs onto every ordered pair in df_base (diagonal uses baseline)."""
    # Map (left, right) -> joint marginal score, half of joint c_tok, parse_ok, len_chars, state
    lookup = {}
    for row in df_joint.itertuples(index=False):
        half_c = row.c_tok / 2.0
        lookup[(row.doc1, row.doc2)] = (row.p_fwd_raw, half_c, row.parse_ok, row.len_chars, row.q10 + row.q11, row.pred_state)
        lookup[(row.doc2, row.doc1)] = (row.p_rev_raw, half_c, row.parse_ok, row.len_chars, row.q01 + row.q11, row.pred_state)

    p_raw = []
    c_front = []
    parse_ok = []
    len_chars = []
    is_joint = []
    for row in df_base.itertuples(index=False):
        key = (row.left_doc_id, row.right_doc_id)
        if key in lookup:
            pr, hc, ok, lc, _, _ = lookup[key]
            p_raw.append(pr)
            c_front.append(hc)
            parse_ok.append(ok)
            len_chars.append(lc)
            is_joint.append(True)
        else:
            # Diagonal pair (a, a): evaluated directly by baseline
            p_raw.append(row.p_true_raw)
            c_front.append(row.c_tok)
            parse_ok.append(row.parse_ok)
            len_chars.append(0)
            is_joint.append(False)

    out = df_base.copy()
    out["j_p_raw"] = p_raw
    out["j_c_front"] = c_front
    out["j_parse_ok"] = parse_ok
    out["j_len_chars"] = len_chars
    out["j_is_joint"] = is_joint
    return out


def expand_shared2b_to_ordered(df_base: pd.DataFrame, df_s2b: pd.DataFrame) -> pd.DataFrame:
    lookup = {}
    for row in df_s2b.itertuples(index=False):
        lookup[(row.doc1, row.doc2)] = (row.pred_fwd, row.p_fwd_raw, row.c_tok_fwd, row.parse_ok_fwd)
        lookup[(row.doc2, row.doc1)] = (row.pred_rev, row.p_rev_raw, row.c_tok_rev, row.parse_ok_rev)

    preds, probs, costs, oks = [], [], [], []
    for row in df_base.itertuples(index=False):
        key = (row.left_doc_id, row.right_doc_id)
        if key in lookup:
            p, pr, c, ok = lookup[key]
            preds.append(p)
            probs.append(pr)
            costs.append(c)
            oks.append(ok)
        else:
            preds.append(row.pred)
            probs.append(row.p_true_raw)
            costs.append(row.c_tok)
            oks.append(row.parse_ok)
    out = df_base.copy()
    out["s2b_pred"] = preds
    out["s2b_p_raw"] = probs
    out["s2b_c_tok"] = costs
    out["s2b_parse_ok"] = oks
    return out


def evaluate_policy_on_aligned(
    df: pd.DataFrame,
    calibrator: Any,
    default_rate: float,
    tau: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
    exclude_diag: bool = False,
) -> dict[str, Any]:
    sub = df[~df["is_diag"]].copy() if exclude_diag else df.copy()
    y_true = sub["gold"].to_numpy(dtype=np.int64)
    p_raw = sub["j_p_raw"].to_numpy(dtype=np.float64)
    p_cal = apply_platt_calibrator(calibrator, p_raw, default_rate=default_rate)
    # Only non-diagonal joint items can fallback; diagonal already ran baseline
    is_joint = sub["j_is_joint"].to_numpy(dtype=bool)
    parse_ok = sub["j_parse_ok"].to_numpy(dtype=bool)

    conf = np.maximum(p_cal, 1.0 - p_cal)
    need_fb = is_joint & ((~parse_ok) | (conf < tau))

    bayes_thresh = l_fp / (l_fp + l_fn)
    pred_joint = (p_cal >= bayes_thresh).astype(np.int64)
    pred_base = sub["pred"].to_numpy(dtype=np.int64)
    pred_final = np.where(need_fb, pred_base, pred_joint)

    c_front = sub["j_c_front"].to_numpy(dtype=np.float64)
    c_base = sub["c_tok"].to_numpy(dtype=np.float64)
    c_final = c_front + np.where(need_fb, c_base, 0.0)

    clusters = sub["left_parent_asin"].to_numpy()
    boot = paired_cluster_bootstrap(
        y_true, pred_final, pred_base, c_final, c_base, clusters, l_fp=l_fp, l_fn=l_fn
    )
    m_op = compute_binary_metrics(y_true, pred_final, l_fp=l_fp, l_fn=l_fn)
    m_bs = compute_binary_metrics(y_true, pred_base, l_fp=l_fp, l_fn=l_fn)
    cal_raw = calibration_metrics(y_true[is_joint], p_raw[is_joint])
    cal_cal = calibration_metrics(y_true[is_joint], p_cal[is_joint])

    return {
        "tau": tau,
        "exclude_diag": exclude_diag,
        "fallback_rate": float(np.mean(need_fb[is_joint])),
        "parse_fail_rate": float(np.mean(~parse_ok[is_joint])),
        "metrics_op": m_op,
        "metrics_base": m_bs,
        "boot": boot,
        "cal_raw": cal_raw,
        "cal_cal": cal_cal,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    dev_qids = ["Q063", "Q064"]
    val_qids = ["Q069", "Q081"]
    all_qids = dev_qids + val_qids

    async with SGLangClient(concurrency=32) as client:
        # 1. Ensure baselines on D_train, D_cal for dev_qids and V for all_qids
        baselines: dict[tuple[str, str], pd.DataFrame] = {}
        for qid in dev_qids:
            for sp in ["D_train", "D_cal", "V"]:
                baselines[(qid, sp)] = await ensure_baseline(qid, sp, client=client)
        for qid in val_qids:
            baselines[(qid, "V")] = await ensure_baseline(qid, "V", client=client)

        # 2. Run Joint 4-state and Shared-input 2-branch
        joints: dict[tuple[str, str], tuple[pd.DataFrame, float]] = {}
        s2bs: dict[tuple[str, str], tuple[pd.DataFrame, float]] = {}
        for qid in dev_qids:
            for sp in ["D_train", "D_cal", "V"]:
                joints[(qid, sp)] = await run_joint_4state(qid, sp, client=client)
                s2bs[(qid, sp)] = await run_shared_two_branch(qid, sp, client=client)
        for qid in val_qids:
            joints[(qid, "V")] = await run_joint_4state(qid, "V", client=client)
            s2bs[(qid, "V")] = await run_shared_two_branch(qid, "V", client=client)

    summary: dict[str, Any] = {"dev": {}, "val_record": {}, "val_query": {}, "structure_audit": {}, "length_strata": {}}

    # 3. Structure audit on D (bidirectional correlation in gold labels & joint predictions)
    for qid in all_qids:
        sp = "D_train" if qid in dev_qids else "V"
        df_b = baselines[(qid, sp)]
        df_j, wall_j = joints[(qid, sp)]
        df_s, wall_s = s2bs[(qid, sp)]
        gold_map = {(r.left_doc_id, r.right_doc_id): r.gold for r in df_b.itertuples(index=False)}
        g_states = {"00": 0, "10": 0, "01": 0, "11": 0}
        for r in df_j.itertuples(index=False):
            g1 = gold_map[(r.doc1, r.doc2)]
            g2 = gold_map[(r.doc2, r.doc1)]
            g_states[f"{g1}{g2}"] += 1
        summary["structure_audit"][f"{qid}_{sp}"] = {
            "n_unordered": len(df_j),
            "gold_4state": g_states,
            "joint_parse_fail": int((~df_j["parse_ok"]).sum()),
            "joint_wall_s": wall_j,
            "shared2b_wall_s": wall_s,
            "shared2b_rev_cache_hit_ratio": float(df_s["cached_tokens_rev"].sum() / max(1, df_s["prompt_tokens_rev"].sum())),
        }

    # 4. Fit pooled & per-query Platt calibrators on D_train, sweep tau on D_cal
    pooled_p_train = []
    pooled_y_train = []
    per_q_cal = {}
    for qid in dev_qids:
        al_tr = expand_joint_to_ordered(baselines[(qid, "D_train")], joints[(qid, "D_train")][0])
        m_j = al_tr["j_is_joint"].to_numpy()
        p_tr = al_tr["j_p_raw"].to_numpy()[m_j]
        y_tr = al_tr["gold"].to_numpy()[m_j]
        pooled_p_train.append(p_tr)
        pooled_y_train.append(y_tr)
        per_q_cal[qid] = (fit_platt_calibrator(p_tr, y_tr), float(np.mean(y_tr)))

    pooled_p = np.concatenate(pooled_p_train)
    pooled_y = np.concatenate(pooled_y_train)
    pooled_cal = fit_platt_calibrator(pooled_p, pooled_y)
    pooled_rate = float(np.mean(pooled_y))

    taus = [0.50, 0.70, 0.85, 0.95, 0.99]

    # Evaluate Dev (D_cal) grid across scenarios + Shared-2-Branch control
    for qid in dev_qids:
        al_cal = expand_joint_to_ordered(baselines[(qid, "D_cal")], joints[(qid, "D_cal")][0])
        s2b_cal = expand_shared2b_to_ordered(baselines[(qid, "D_cal")], s2bs[(qid, "D_cal")][0])
        cal_q, rate_q = per_q_cal[qid]

        q_res: dict[str, Any] = {"grid_per_q_cal": {}, "grid_pooled_cal": {}, "shared2b_vs_base": {}}
        for sname, (lfp, lfn) in LOSS_SCENARIOS.items():
            q_res["grid_per_q_cal"][sname] = [
                evaluate_policy_on_aligned(al_cal, cal_q, rate_q, tau, lfp, lfn) for tau in taus
            ]
            q_res["grid_pooled_cal"][sname] = [
                evaluate_policy_on_aligned(al_cal, pooled_cal, pooled_rate, tau, lfp, lfn) for tau in taus
            ]
            q_res["shared2b_vs_base"][sname] = paired_cluster_bootstrap(
                s2b_cal["gold"].to_numpy(),
                s2b_cal["s2b_pred"].to_numpy(),
                s2b_cal["pred"].to_numpy(),
                s2b_cal["s2b_c_tok"].to_numpy(),
                s2b_cal["c_tok"].to_numpy(),
                s2b_cal["left_parent_asin"].to_numpy(),
                l_fp=lfp,
                l_fn=lfn,
            )
        summary["dev"][qid] = q_res

        # Length strata analysis on D_cal (tertiles of j_len_chars among non-diagonal)
        nd = al_cal[al_cal["j_is_joint"]].copy()
        q33, q66 = np.quantile(nd["j_len_chars"], [0.333, 0.667])
        strata = {}
        for label, mask in [
            ("short", nd["j_len_chars"] <= q33),
            ("medium", (nd["j_len_chars"] > q33) & (nd["j_len_chars"] <= q66)),
            ("long", nd["j_len_chars"] > q66),
        ]:
            sub = nd[mask]
            p_c = apply_platt_calibrator(cal_q, sub["j_p_raw"].to_numpy(), rate_q)
            pred_j = (p_c >= 0.5).astype(np.int64)
            strata[label] = {
                "n": int(len(sub)),
                "mean_len_chars": float(sub["j_len_chars"].mean()),
                "cost_ratio_tau05": float(sub["j_c_front"].sum() / sub["c_tok"].sum()),
                "delta_loss_tau05": float(
                    compute_binary_metrics(sub["gold"].to_numpy(), pred_j)["loss"]
                    - compute_binary_metrics(sub["gold"].to_numpy(), sub["pred"].to_numpy())["loss"]
                ),
            }
        summary["length_strata"][qid] = strata

    # 5. Frozen selection rule: pick tau from D_cal that minimizes cost while meeting delta_loss <= 0.005 (fallback to tau=0.95 if none)
    # Also evaluate tau=0.50 (pure joint, no fallback) and tau=0.85 (moderate fallback) on V-record and V-query for complete boundary picture
    def pick_frozen_tau(grid_balanced: list[dict[str, Any]]) -> float:
        passing = [g for g in grid_balanced if g["boot"]["delta_loss"] <= 0.005]
        if passing:
            best = min(passing, key=lambda g: g["boot"]["cost_ratio"])
            return float(best["tau"])
        return 0.95

    frozen_taus = {qid: pick_frozen_tau(summary["dev"][qid]["grid_per_q_cal"]["balanced"]) for qid in dev_qids}
    # For V-query (unseen predicate), use pooled calibrator and conservative tau=0.85 (plus report tau=0.50 and 0.95)
    summary["frozen_selection"] = {
        "v_record_taus": frozen_taus,
        "v_query_primary_tau": 0.85,
        "v_query_calibrator": "pooled_D_train_platt",
    }

    # Evaluate V-record (Q063, Q064 on V)
    for qid in dev_qids:
        al_v = expand_joint_to_ordered(baselines[(qid, "V")], joints[(qid, "V")][0])
        s2b_v = expand_shared2b_to_ordered(baselines[(qid, "V")], s2bs[(qid, "V")][0])
        cal_q, rate_q = per_q_cal[qid]
        tau_sel = frozen_taus[qid]
        vres: dict[str, Any] = {"selected_tau": tau_sel, "by_scenario": {}, "shared2b_vs_base": {}, "no_diag_balanced": {}}
        for sname, (lfp, lfn) in LOSS_SCENARIOS.items():
            vres["by_scenario"][sname] = {
                "selected": evaluate_policy_on_aligned(al_v, cal_q, rate_q, tau_sel, lfp, lfn),
                "tau_0.50": evaluate_policy_on_aligned(al_v, cal_q, rate_q, 0.50, lfp, lfn),
                "tau_0.95": evaluate_policy_on_aligned(al_v, cal_q, rate_q, 0.95, lfp, lfn),
            }
            vres["shared2b_vs_base"][sname] = paired_cluster_bootstrap(
                s2b_v["gold"].to_numpy(),
                s2b_v["s2b_pred"].to_numpy(),
                s2b_v["pred"].to_numpy(),
                s2b_v["s2b_c_tok"].to_numpy(),
                s2b_v["c_tok"].to_numpy(),
                s2b_v["left_parent_asin"].to_numpy(),
                l_fp=lfp,
                l_fn=lfn,
            )
        vres["no_diag_balanced"] = evaluate_policy_on_aligned(al_v, cal_q, rate_q, tau_sel, 1.0, 1.0, exclude_diag=True)
        summary["val_record"][qid] = vres

    # Evaluate V-query (Q069, Q081 on V) using pooled calibrator
    for qid in val_qids:
        al_v = expand_joint_to_ordered(baselines[(qid, "V")], joints[(qid, "V")][0])
        s2b_v = expand_shared2b_to_ordered(baselines[(qid, "V")], s2bs[(qid, "V")][0])
        vres = {"by_scenario": {}, "shared2b_vs_base": {}, "no_diag_balanced": {}}
        for sname, (lfp, lfn) in LOSS_SCENARIOS.items():
            vres["by_scenario"][sname] = {
                "tau_0.50": evaluate_policy_on_aligned(al_v, pooled_cal, pooled_rate, 0.50, lfp, lfn),
                "tau_0.85": evaluate_policy_on_aligned(al_v, pooled_cal, pooled_rate, 0.85, lfp, lfn),
                "tau_0.95": evaluate_policy_on_aligned(al_v, pooled_cal, pooled_rate, 0.95, lfp, lfn),
            }
            vres["shared2b_vs_base"][sname] = paired_cluster_bootstrap(
                s2b_v["gold"].to_numpy(),
                s2b_v["s2b_pred"].to_numpy(),
                s2b_v["pred"].to_numpy(),
                s2b_v["s2b_c_tok"].to_numpy(),
                s2b_v["c_tok"].to_numpy(),
                s2b_v["left_parent_asin"].to_numpy(),
                l_fp=lfp,
                l_fn=lfn,
            )
        vres["no_diag_balanced"] = evaluate_policy_on_aligned(al_v, pooled_cal, pooled_rate, 0.85, 1.0, 1.0, exclude_diag=True)
        summary["val_query"][qid] = vres

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op01 complete! Summary saved to {out_path}")

    # Print concise report
    for qid in dev_qids:
        print(f"\n=== DEV D_cal {qid} (balanced) ===")
        for g in summary["dev"][qid]["grid_per_q_cal"]["balanced"]:
            b = g["boot"]
            print(
                f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} "
                f"loss_op={b['loss_op']:.4f} loss_bs={b['loss_base']:.4f} "
                f"dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} "
                f"cost_ratio={b['cost_ratio']:.3f} verdict={b['tolerance_verdicts']['primary']}"
            )
        sb = summary["dev"][qid]["shared2b_vs_base"]["balanced"]
        print(f"  [Shared-2B] dLoss={sb['delta_loss']:+.4f} CI={sb['delta_loss_ci95']} cost_ratio={sb['cost_ratio']:.3f}")

    for qid in dev_qids:
        print(f"\n=== VAL-RECORD {qid} (V, balanced) ===")
        for k, g in summary["val_record"][qid]["by_scenario"]["balanced"].items():
            b = g["boot"]
            print(
                f"  {k} (tau={g['tau']:.2f}) fb={g['fallback_rate']:.3f} "
                f"loss_op={b['loss_op']:.4f} loss_bs={b['loss_base']:.4f} "
                f"dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} "
                f"cost_ratio={b['cost_ratio']:.3f} verdict={b['tolerance_verdicts']['primary']}"
            )

    for qid in val_qids:
        print(f"\n=== VAL-QUERY {qid} (V, balanced) ===")
        for k, g in summary["val_query"][qid]["by_scenario"]["balanced"].items():
            b = g["boot"]
            print(
                f"  {k} (tau={g['tau']:.2f}) fb={g['fallback_rate']:.3f} "
                f"loss_op={b['loss_op']:.4f} loss_bs={b['loss_base']:.4f} "
                f"dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} "
                f"cost_ratio={b['cost_ratio']:.3f} verdict={b['tolerance_verdicts']['primary']}"
            )
        sb = summary["val_query"][qid]["shared2b_vs_base"]["balanced"]
        print(f"  [Shared-2B] dLoss={sb['delta_loss']:+.4f} CI={sb['delta_loss_ci95']} cost_ratio={sb['cost_ratio']:.3f}")


if __name__ == "__main__":
    asyncio.run(run_all())

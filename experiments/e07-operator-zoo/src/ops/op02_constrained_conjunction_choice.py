"""Operator 2: Constrained Compression (3-state antisymmetric, 7-state triple) & Conjunction Joint State Choice (4-state)."""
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

OP_DIR = RUNS_DIR / "op02_constrained_conjunction_choice"

SYSTEM_3STATE_ANTISYM = (
    "You are a precise comparison judge evaluating an antisymmetric ordering condition between Record 1 and Record 2.\n"
    "Rules:\n"
    "1. Rely strictly on the provided fields.\n"
    "2. Output ONLY a single letter:\n"
    "   A = Record 1 > Record 2 (only Forward 1->2 holds)\n"
    "   B = Record 2 > Record 1 (only Reverse 2->1 holds)\n"
    "   C = Neither / Tie / Incomparable (neither direction holds)"
)

SYSTEM_7STATE_TRIPLE = (
    "You are a precise comparison judge ranking three records (Record 1, Record 2, Record 3) "
    "under the given strict comparison condition.\n"
    "Rules:\n"
    "1. Rely strictly on the provided fields.\n"
    "2. If a strict total order holds (A > B > C means A beats B, B beats C, and A beats C), output one of A-F:\n"
    "   A = 1 > 2 > 3\n"
    "   B = 1 > 3 > 2\n"
    "   C = 2 > 1 > 3\n"
    "   D = 2 > 3 > 1\n"
    "   E = 3 > 1 > 2\n"
    "   F = 3 > 2 > 1\n"
    "3. If any pair is tied, incomparable, or violates transitivity, output G.\n"
    "4. Output ONLY a single letter: A, B, C, D, E, F, or G."
)

SYSTEM_4STATE_CONJ = (
    "You are a precise semantic-join judge evaluating TWO separate conditions (Condition 1 and Condition 2) "
    "on the same ordered (Left, Right) record pair.\n"
    "Rules:\n"
    "1. Rely strictly on the provided fields for each condition; do not relax either condition.\n"
    "2. Output ONLY a single letter:\n"
    "   A = Neither Condition 1 nor Condition 2 holds (00)\n"
    "   B = ONLY Condition 1 holds (10)\n"
    "   C = ONLY Condition 2 holds (01)\n"
    "   D = BOTH Condition 1 and Condition 2 hold (11)"
)

# Mapping from triple strict order A-F to the 6 directed edges (1->2, 2->1, 1->3, 3->1, 2->3, 3->2)
TRIPLE_ORDER_EDGES = {
    "A": (1, 0, 1, 0, 1, 0),  # 1>2>3
    "B": (1, 0, 1, 0, 0, 1),  # 1>3>2
    "C": (0, 1, 1, 0, 1, 0),  # 2>1>3
    "D": (0, 1, 0, 1, 1, 0),  # 2>3>1
    "E": (1, 0, 0, 1, 0, 1),  # 3>1>2
    "F": (0, 1, 0, 1, 0, 1),  # 3>2>1
}


def _parse_single_letter(text: str | None, valid: tuple[str, ...]) -> str | None:
    if not text:
        return None
    s = text.strip().upper()
    for ch in valid:
        if s == ch or s.startswith(ch + " ") or s.startswith(ch + ".") or s.startswith(ch + ":") or s.startswith(ch + "="):
            return ch
    for ch in s:
        if ch in valid:
            return ch
    return None


async def run_3state_antisym(qid: str, split: str, client: SGLangClient) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"antisym3_{qid}_{split}.parquet"
    meta_path = OP_DIR / f"antisym3_{qid}_{split}.meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), float(json.loads(meta_path.read_text())["wall_s"])

    q = load_queries()[qid]
    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cols = list(dict.fromkeys(l_cols + r_cols))
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])

    pairs = []
    msgs = []
    for i in range(len(doc_ids)):
        for j in range(i + 1, len(doc_ids)):
            d1, d2 = doc_ids[i], doc_ids[j]
            pairs.append((d1, d2))
            prompt = (
                f"[Condition (Left={l_alias}, Right={r_alias})]\n{cond}\n\n"
                f"[Record 1]\n{format_record_fields(cols, df_p.loc[d1])}\n\n"
                f"[Record 2]\n{format_record_fields(cols, df_p.loc[d2])}\n\n"
                "[Task]\nA = Only (1 -> 2), B = Only (2 -> 1), C = Neither/Tie.\n"
                "Output ONLY a single letter: A, B, or C."
            )
            msgs.append([
                {"role": "system", "content": SYSTEM_3STATE_ANTISYM},
                {"role": "user", "content": prompt},
            ])

    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for (d1, d2), resp in zip(pairs, resps):
        lbl = _parse_single_letter(resp.content, ("A", "B", "C"))
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, ["A", "B", "C"])
        rows.append({
            "doc1": d1,
            "doc2": d2,
            "pred_state": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "p_fwd_raw": probs["A"],
            "p_rev_raw": probs["B"],
            "p_neither_raw": probs["C"],
            "valid_mass": mass,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
            "c_tok": resp.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"qid": qid, "split": split, "n_pairs": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


def build_edge_covering_triples(doc_ids: list[str], max_triples: int = 200, seed: int = 20261130) -> list[tuple[str, str, str]]:
    """Sample deterministic triples (a < b < c) to audit 6-state compression + G-absorption."""
    rng = np.random.default_rng(seed)
    n = len(doc_ids)
    all_triples = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                all_triples.append((doc_ids[i], doc_ids[j], doc_ids[k]))
    if len(all_triples) <= max_triples:
        return all_triples
    idx = rng.choice(len(all_triples), size=max_triples, replace=False)
    idx.sort()
    return [all_triples[i] for i in idx]


async def run_7state_triples(qid: str, split: str, client: SGLangClient, max_triples: int = 200) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"triple7_{qid}_{split}.parquet"
    meta_path = OP_DIR / f"triple7_{qid}_{split}.meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), float(json.loads(meta_path.read_text())["wall_s"])

    q = load_queries()[qid]
    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cols = list(dict.fromkeys(l_cols + r_cols))
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])

    triples = build_edge_covering_triples(doc_ids, max_triples=max_triples)
    msgs = []
    for d1, d2, d3 in triples:
        prompt = (
            f"[Condition (Left={l_alias}, Right={r_alias})]\n{cond}\n\n"
            f"[Record 1]\n{format_record_fields(cols, df_p.loc[d1])}\n\n"
            f"[Record 2]\n{format_record_fields(cols, df_p.loc[d2])}\n\n"
            f"[Record 3]\n{format_record_fields(cols, df_p.loc[d3])}\n\n"
            "[Task]\nA=1>2>3, B=1>3>2, C=2>1>3, D=2>3>1, E=3>1>2, F=3>2>1, G=Tie/Incomparable/Cycle.\n"
            "Output ONLY a single letter: A, B, C, D, E, F, or G."
        )
        msgs.append([
            {"role": "system", "content": SYSTEM_7STATE_TRIPLE},
            {"role": "user", "content": prompt},
        ])

    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    labels = ["A", "B", "C", "D", "E", "F", "G"]
    rows = []
    for (d1, d2, d3), resp in zip(triples, resps):
        lbl = _parse_single_letter(resp.content, tuple(labels))
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, labels)
        row_d = {
            "d1": d1, "d2": d2, "d3": d3,
            "pred_state": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "valid_mass": mass,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
            "c_tok": resp.c_tok,
        }
        for k in labels:
            row_d[f"q_{k}"] = probs[k]
        rows.append(row_d)
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"qid": qid, "split": split, "n_triples": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


async def run_4state_conjunction(
    task_name: str, qid1: str, qid2: str, split: str, client: SGLangClient
) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"conj4_{task_name}_{split}.parquet"
    meta_path = OP_DIR / f"conj4_{task_name}_{split}.meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), float(json.loads(meta_path.read_text())["wall_s"])

    queries = load_queries()
    q1, q2 = queries[qid1], queries[qid2]
    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")

    l1_a, l1_cols, r1_a, r1_cols = extract_join_columns(q1)
    l2_a, l2_cols, r2_a, r2_cols = extract_join_columns(q2)
    l_cols = list(dict.fromkeys(l1_cols + l2_cols))
    r_cols = list(dict.fromkeys(r1_cols + r2_cols))
    c1 = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q1["filter"])
    c2 = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q2["filter"])

    pairs = []
    msgs = []
    for d1 in doc_ids:
        for d2 in doc_ids:
            pairs.append((d1, d2))
            prompt = (
                f"[Condition 1 ({qid1}, Left={l1_a}, Right={r1_a})]\n{c1}\n\n"
                f"[Condition 2 ({qid2}, Left={l2_a}, Right={r2_a})]\n{c2}\n\n"
                f"[Left Record]\n{format_record_fields(l_cols, df_p.loc[d1])}\n\n"
                f"[Right Record]\n{format_record_fields(r_cols, df_p.loc[d2])}\n\n"
                "[Task]\nWhich conditions hold for this ordered (Left, Right) pair?\n"
                "A = Neither (00), B = Only Cond 1 (10), C = Only Cond 2 (01), D = Both Cond 1 & Cond 2 (11).\n"
                "Output ONLY a single letter: A, B, C, or D."
            )
            msgs.append([
                {"role": "system", "content": SYSTEM_4STATE_CONJ},
                {"role": "user", "content": prompt},
            ])

    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for (d1, d2), resp in zip(pairs, resps):
        lbl = _parse_single_letter(resp.content, ("A", "B", "C", "D"))
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, ["A", "B", "C", "D"])
        rows.append({
            "left_doc_id": d1,
            "right_doc_id": d2,
            "pred_state": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "q00": probs["A"],
            "q10": probs["B"],
            "q01": probs["C"],
            "q11": probs["D"],
            "valid_mass": mass,
            "prompt_tokens": resp.prompt_tokens,
            "cached_tokens": resp.cached_tokens,
            "completion_tokens": resp.completion_tokens,
            "c_tok": resp.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"task": task_name, "split": split, "n_pairs": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


def audit_q064_structure(df_base: pd.DataFrame, triples: list[tuple[str, str, str]]) -> dict[str, Any]:
    gmap = {(r.left_doc_id, r.right_doc_id): int(r.gold) for r in df_base.itertuples(index=False)}
    docs = sorted(df_base["left_doc_id"].unique().tolist())
    # Pairwise audit (non-diag)
    st = {"00": 0, "10": 0, "01": 0, "11": 0}
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            g1, g2 = gmap[(docs[i], docs[j])], gmap[(docs[j], docs[i])]
            st[f"{g1}{g2}"] += 1
    tot_p = sum(st.values())

    # Triple audit: how many triples satisfy one of the 6 strict total orders?
    strict_6 = 0
    for d1, d2, d3 in triples:
        vec = (
            gmap[(d1, d2)], gmap[(d2, d1)],
            gmap[(d1, d3)], gmap[(d3, d1)],
            gmap[(d2, d3)], gmap[(d3, d2)],
        )
        if vec in TRIPLE_ORDER_EDGES.values():
            strict_6 += 1
    return {
        "n_unordered_pairs": tot_p,
        "gold_pair_states": st,
        "antisym_violation_rate_11": st["11"] / max(1, tot_p),
        "tie_or_incomparable_rate_00": st["00"] / max(1, tot_p),
        "n_triples_audited": len(triples),
        "strict_total_order_rate_6state": strict_6 / max(1, len(triples)),
        "non_6state_violation_rate": 1.0 - strict_6 / max(1, len(triples)),
    }


def eval_3state_aligned(
    df_base: pd.DataFrame, df_3s: pd.DataFrame, calibrator: Any, default_rate: float, tau: float, l_fp: float = 1.0, l_fn: float = 1.0
) -> dict[str, Any]:
    lookup = {}
    for r in df_3s.itertuples(index=False):
        hc = r.c_tok / 2.0
        lookup[(r.doc1, r.doc2)] = (r.p_fwd_raw, hc, r.parse_ok)
        lookup[(r.doc2, r.doc1)] = (r.p_rev_raw, hc, r.parse_ok)
    p_raw, c_front, ok, is_j = [], [], [], []
    for r in df_base.itertuples(index=False):
        k = (r.left_doc_id, r.right_doc_id)
        if k in lookup:
            pr, hc, pok = lookup[k]
            p_raw.append(pr); c_front.append(hc); ok.append(pok); is_j.append(True)
        else:
            p_raw.append(r.p_true_raw); c_front.append(r.c_tok); ok.append(r.parse_ok); is_j.append(False)
    p_raw_a = np.array(p_raw, dtype=np.float64)
    c_front_a = np.array(c_front, dtype=np.float64)
    ok_a = np.array(ok, dtype=bool)
    is_j_a = np.array(is_j, dtype=bool)
    p_cal = apply_platt_calibrator(calibrator, p_raw_a, default_rate=default_rate)
    conf = np.maximum(p_cal, 1.0 - p_cal)
    need_fb = is_j_a & ((~ok_a) | (conf < tau))
    thresh = l_fp / (l_fp + l_fn)
    pred_op = np.where(need_fb, df_base["pred"].to_numpy(), (p_cal >= thresh).astype(np.int64))
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    c_op = c_front_a + np.where(need_fb, c_base, 0.0)
    boot = paired_cluster_bootstrap(
        df_base["gold"].to_numpy(), pred_op, df_base["pred"].to_numpy(), c_op, c_base,
        df_base["left_parent_asin"].to_numpy(), l_fp=l_fp, l_fn=l_fn
    )
    return {
        "tau": tau,
        "fallback_rate": float(np.mean(need_fb[is_j_a])),
        "boot": boot,
        "cal_raw": calibration_metrics(df_base["gold"].to_numpy()[is_j_a], p_raw_a[is_j_a]),
        "cal_cal": calibration_metrics(df_base["gold"].to_numpy()[is_j_a], p_cal[is_j_a]),
    }


def eval_7state_triples(df_base: pd.DataFrame, df_t7: pd.DataFrame, tau: float = 0.85, l_fp: float = 1.0, l_fn: float = 1.0) -> dict[str, Any]:
    """Evaluate 7-state triple predictions on all 6 directed edges of each sampled triple (G or conf<tau -> fallback to pairwise)."""
    bmap = {
        (r.left_doc_id, r.right_doc_id): (int(r.gold), int(r.pred), float(r.c_tok), str(r.left_parent_asin))
        for r in df_base.itertuples(index=False)
    }
    y_true, p_op, p_bs, c_op, c_bs, cl = [], [], [], [], [], []
    n_fb_triples = 0
    n_g_triples = 0
    for r in df_t7.itertuples(index=False):
        edges = [
            (r.d1, r.d2), (r.d2, r.d1),
            (r.d1, r.d3), (r.d3, r.d1),
            (r.d2, r.d3), (r.d3, r.d2),
        ]
        # Max prob among A..F
        af_probs = [getattr(r, f"q_{k}") for k in ("A", "B", "C", "D", "E", "F")]
        best_idx = int(np.argmax(af_probs))
        best_lbl = ("A", "B", "C", "D", "E", "F")[best_idx]
        best_p = af_probs[best_idx]
        is_g = (r.pred_state == "G") or (not r.parse_ok)
        if is_g:
            n_g_triples += 1
        fb = is_g or (best_p < tau)
        if fb:
            n_fb_triples += 1
        edge_preds = TRIPLE_ORDER_EDGES[best_lbl]
        for idx_e, (u, v) in enumerate(edges):
            g, bp, bc, pasin = bmap[(u, v)]
            y_true.append(g)
            p_bs.append(bp)
            c_bs.append(bc)
            cl.append(pasin)
            if fb:
                p_op.append(bp)
                c_op.append(r.c_tok / 6.0 + bc)
            else:
                p_op.append(edge_preds[idx_e])
                c_op.append(r.c_tok / 6.0)
    boot = paired_cluster_bootstrap(
        np.array(y_true), np.array(p_op), np.array(p_bs), np.array(c_op), np.array(c_bs), np.array(cl), l_fp=l_fp, l_fn=l_fn
    )
    return {
        "tau": tau,
        "n_triples": len(df_t7),
        "g_absorption_rate": n_g_triples / max(1, len(df_t7)),
        "triple_fallback_rate": n_fb_triples / max(1, len(df_t7)),
        "boot": boot,
    }


def eval_conjunction(
    df_b1: pd.DataFrame,
    df_b2: pd.DataFrame,
    df_conj: pd.DataFrame,
    calibrator: Any,
    default_rate: float,
    tau: float,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    m1 = df_b1.set_index(["left_doc_id", "right_doc_id"])
    m2 = df_b2.set_index(["left_doc_id", "right_doc_id"])
    c = df_conj.set_index(["left_doc_id", "right_doc_id"]).loc[m1.index]

    y_true = ((m1["gold"].to_numpy() == 1) & (m2["gold"].to_numpy() == 1)).astype(np.int64)
    pred_base = ((m1["pred"].to_numpy() == 1) & (m2["pred"].to_numpy() == 1)).astype(np.int64)
    # Two baselines: (1) full independent pairwise both predicates; (2) short-circuit (run pred1, only run pred2 if pred1==1)
    cost_base_full = m1["c_tok"].to_numpy() + m2["c_tok"].to_numpy()
    cost_base_sc = m1["c_tok"].to_numpy() + np.where(m1["pred"].to_numpy() == 1, m2["c_tok"].to_numpy(), 0.0)

    p_raw = c["q11"].to_numpy(dtype=np.float64)
    p_cal = apply_platt_calibrator(calibrator, p_raw, default_rate=default_rate)
    ok = c["parse_ok"].to_numpy(dtype=bool)
    conf = np.maximum(p_cal, 1.0 - p_cal)
    need_fb = (~ok) | (conf < tau)
    thresh = l_fp / (l_fp + l_fn)
    pred_op = np.where(need_fb, pred_base, (p_cal >= thresh).astype(np.int64))
    cost_op = c["c_tok"].to_numpy() + np.where(need_fb, cost_base_sc, 0.0)

    clusters = m1["left_parent_asin"].to_numpy()
    boot_vs_full = paired_cluster_bootstrap(y_true, pred_op, pred_base, cost_op, cost_base_full, clusters, l_fp, l_fn)
    boot_vs_sc = paired_cluster_bootstrap(y_true, pred_op, pred_base, cost_op, cost_base_sc, clusters, l_fp, l_fn)
    return {
        "tau": tau,
        "gold_conj_pos": int(y_true.sum()),
        "gold_p1_pos": int(m1["gold"].sum()),
        "gold_p2_pos": int(m2["gold"].sum()),
        "fallback_rate": float(np.mean(need_fb)),
        "boot_vs_full": boot_vs_full,
        "boot_vs_short_circuit": boot_vs_sc,
        "cal_raw": calibration_metrics(y_true, p_raw),
        "cal_cal": calibration_metrics(y_true, p_cal),
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    async with SGLangClient(concurrency=32) as client:
        # 1. Baselines
        b_q64_tr = await ensure_baseline("Q064", "D_train", client=client)
        b_q64_cal = await ensure_baseline("Q064", "D_cal", client=client)
        b_q64_v = await ensure_baseline("Q064", "V", client=client)

        b_q62_tr = await ensure_baseline("Q062", "D_train", client=client)
        b_q62_cal = await ensure_baseline("Q062", "D_cal", client=client)
        b_q83_tr = await ensure_baseline("Q083", "D_train", client=client)
        b_q83_cal = await ensure_baseline("Q083", "D_cal", client=client)

        b_q79_v = await ensure_baseline("Q079", "V", client=client)
        b_q82_v = await ensure_baseline("Q082", "V", client=client)

        # 2. Op 2a: Q064 3-state & 7-state triples
        s3_tr, _ = await run_3state_antisym("Q064", "D_train", client=client)
        s3_cal, _ = await run_3state_antisym("Q064", "D_cal", client=client)
        s3_v, _ = await run_3state_antisym("Q064", "V", client=client)

        t7_cal, _ = await run_7state_triples("Q064", "D_cal", client=client, max_triples=200)
        t7_v, _ = await run_7state_triples("Q064", "V", client=client, max_triples=200)

        # 3. Op 2b: Conjunction 4-state
        conj_d_tr, _ = await run_4state_conjunction("D_conj", "Q062", "Q083", "D_train", client=client)
        conj_d_cal, _ = await run_4state_conjunction("D_conj", "Q062", "Q083", "D_cal", client=client)
        conj_v, _ = await run_4state_conjunction("V_conj", "Q079", "Q082", "V", client=client)

    summary: dict[str, Any] = {}

    # Audit Q064 structure
    splits = load_splits()
    summary["q064_structure_audit"] = {
        "D_cal": audit_q064_structure(b_q64_cal, build_edge_covering_triples(sorted(splits["doc_ids"]["products_sf100"]["D_cal"]), 200)),
        "V": audit_q064_structure(b_q64_v, build_edge_covering_triples(sorted(splits["doc_ids"]["products_sf100"]["V"]), 200)),
    }

    # Fit 3-state Platt calibrator on D_train
    gmap_tr = {(r.left_doc_id, r.right_doc_id): int(r.gold) for r in b_q64_tr.itertuples(index=False)}
    p_tr_3s, y_tr_3s = [], []
    for r in s3_tr.itertuples(index=False):
        p_tr_3s.extend([r.p_fwd_raw, r.p_rev_raw])
        y_tr_3s.extend([gmap_tr[(r.doc1, r.doc2)], gmap_tr[(r.doc2, r.doc1)]])
    cal_3s = fit_platt_calibrator(np.array(p_tr_3s), np.array(y_tr_3s))
    rate_3s = float(np.mean(y_tr_3s))

    taus = [0.50, 0.70, 0.85, 0.95, 0.99]
    summary["op2a_3state_dev_cal"] = {
        sn: [eval_3state_aligned(b_q64_cal, s3_cal, cal_3s, rate_3s, t, lfp, lfn) for t in taus]
        for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
    }
    summary["op2a_3state_val_record"] = {
        sn: [eval_3state_aligned(b_q64_v, s3_v, cal_3s, rate_3s, t, lfp, lfn) for t in [0.50, 0.85, 0.95]]
        for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
    }

    summary["op2a_7state_triples"] = {
        "D_cal": [eval_7state_triples(b_q64_cal, t7_cal, tau=t) for t in [0.50, 0.85, 0.95]],
        "V": [eval_7state_triples(b_q64_v, t7_v, tau=t) for t in [0.50, 0.85, 0.95]],
    }

    # Fit 4-state conjunction calibrator on D_train
    m1_tr = b_q62_tr.set_index(["left_doc_id", "right_doc_id"])
    m2_tr = b_q83_tr.set_index(["left_doc_id", "right_doc_id"])
    c_tr = conj_d_tr.set_index(["left_doc_id", "right_doc_id"]).loc[m1_tr.index]
    y_conj_tr = ((m1_tr["gold"].to_numpy() == 1) & (m2_tr["gold"].to_numpy() == 1)).astype(np.int64)
    cal_conj = fit_platt_calibrator(c_tr["q11"].to_numpy(), y_conj_tr)
    rate_conj = float(np.mean(y_conj_tr))

    summary["op2b_conj_dev_cal"] = {
        sn: [eval_conjunction(b_q62_cal, b_q83_cal, conj_d_cal, cal_conj, rate_conj, t, lfp, lfn) for t in taus]
        for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
    }
    summary["op2b_conj_val_query"] = {
        sn: [eval_conjunction(b_q79_v, b_q82_v, conj_v, cal_conj, rate_conj, t, lfp, lfn) for t in [0.50, 0.85, 0.95]]
        for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
    }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op02 complete! Summary saved to {out_path}")
    print("Q064 structure audit:", json.dumps(summary["q064_structure_audit"], indent=2))
    for k in ["op2a_3state_dev_cal", "op2a_3state_val_record"]:
        print(f"\n=== {k} (balanced) ===")
        for g in summary[k]["balanced"]:
            b = g["boot"]
            print(f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}")
    print("\n=== op2a_7state_triples ===")
    for sp in ["D_cal", "V"]:
        for g in summary["op2a_7state_triples"][sp]:
            b = g["boot"]
            print(f"  {sp} tau={g['tau']:.2f} G_rate={g['g_absorption_rate']:.3f} fb={g['triple_fallback_rate']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f}")
    for k in ["op2b_conj_dev_cal", "op2b_conj_val_query"]:
        print(f"\n=== {k} (balanced) ===")
        for g in summary[k]["balanced"]:
            bf = g["boot_vs_full"]
            bs = g["boot_vs_short_circuit"]
            print(f"  tau={g['tau']:.2f} pos={g['gold_conj_pos']} fb={g['fallback_rate']:.3f} dLoss={bf['delta_loss']:+.4f} CI={bf['delta_loss_ci95']} vs_full={bf['cost_ratio']:.3f} vs_sc={bs['cost_ratio']:.3f}")


if __name__ == "__main__":
    asyncio.run(run_all())

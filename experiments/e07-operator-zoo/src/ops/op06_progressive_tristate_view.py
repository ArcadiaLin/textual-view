"""Operator 6: Epistemic Three-State Progressive View Choice Operator (Short View -> {Established, Falsified, Insufficient} -> Full Fallback)."""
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
    format_record_fields,
    load_queries,
    load_slice,
    parse_verdict,
    render_field_value,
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
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op06_progressive_tristate_view"

SYSTEM_TRISTATE = (
    "You are a precise progressive-screening judge given ONLY a PARTIAL (short) view of the record(s).\n"
    "Distinguish carefully between 'evidence is missing from this partial view' vs 'the partial view explicitly falsifies the condition'.\n"
    "Output ONLY a single letter:\n"
    "  A = ESTABLISHED (the partial view alone already proves the condition is TRUE)\n"
    "  B = FALSIFIED (the partial view alone explicitly contradicts/falsifies the condition, so it MUST be FALSE)\n"
    "  C = INSUFFICIENT (need to read the remaining full fields to decide)"
)


def _short_view_text(qid: str, row_l: pd.Series, row_r: pd.Series | None = None) -> str:
    """Strictly extract short view ONLY from the query's allowed columns."""
    q = load_queries()[qid]
    if row_r is None:
        cols = extract_filter_columns(q)
        if "product_title" in cols:
            return format_record_fields(["product_title"], row_l)
        # Fallback: first allowed column truncated to 240 chars
        c0 = cols[0]
        return f"### {c0} (short excerpt)\n{render_field_value(c0, row_l[c0])[:240]}"
    else:
        l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
        if "product_title" in l_cols:
            l_short = format_record_fields(["product_title"], row_l, prefix=f"{l_alias}.")
        else:
            c0 = l_cols[0]
            l_short = f"### {l_alias}.{c0} (short excerpt)\n{render_field_value(c0, row_l[c0])[:240]}"
        if "product_title" in r_cols:
            r_short = format_record_fields(["product_title"], row_r, prefix=f"{r_alias}.")
        elif "review_text" in r_cols:
            r_short = f"### {r_alias}.review_text\n{render_field_value('review_text', row_r['review_text'])}"
        else:
            c0 = r_cols[0]
            r_short = f"### {r_alias}.{c0} (short excerpt)\n{render_field_value(c0, row_r[c0])[:240]}"
        return f"[Left Short View ({l_alias})]\n{l_short}\n\n[Right Short View ({r_alias})]\n{r_short}"


def _parse_abc(text: str | None) -> str | None:
    if not text:
        return None
    s = text.strip().upper()
    for ch in ("A", "B", "C"):
        if s == ch or s.startswith(ch + " ") or s.startswith(ch + ".") or s.startswith(ch + ":"):
            return ch
    for ch in s:
        if ch in ("A", "B", "C"):
            return ch
    return None


async def run_short_views(
    qid: str,
    split: str,
    is_join: bool,
    df_base: pd.DataFrame,
    left_slice: str,
    right_slice: str | None,
    client: SGLangClient,
) -> pd.DataFrame:
    cache_path = OP_DIR / f"short_{qid}_{split}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    q = load_queries()[qid]
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
    df_l = load_slice(left_slice).set_index("doc_id")
    df_r = load_slice(right_slice).set_index("doc_id") if right_slice else None

    tri_msgs = []
    bin_msgs = []
    for r in df_base.itertuples(index=False):
        if is_join:
            sv = _short_view_text(qid, df_l.loc[r.left_doc_id], df_r.loc[r.right_doc_id])
            sys_bin = SYSTEM_PROMPT_JOIN
        else:
            sv = _short_view_text(qid, df_l.loc[r.doc_id], None)
            sys_bin = SYSTEM_PROMPT_FILTER

        tri_prompt = (
            f"[Condition]\n{cond}\n\n"
            f"{sv}\n\n"
            "[Task]\nBased ONLY on this partial short view:\n"
            "A = ESTABLISHED (definitely TRUE), B = FALSIFIED (definitely FALSE), C = INSUFFICIENT (must read full fields).\n"
            "Output ONLY a single letter: A, B, or C."
        )
        bin_prompt = (
            f"[Condition]\n{cond}\n\n"
            f"{sv}\n\n"
            "[Task]\nBased on this partial short view, does it satisfy [Condition]?\n"
            "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
        )
        tri_msgs.append([{"role": "system", "content": SYSTEM_TRISTATE}, {"role": "user", "content": tri_prompt}])
        bin_msgs.append([{"role": "system", "content": sys_bin}, {"role": "user", "content": bin_prompt}])

    tri_resps, _ = await client.chat_batch(tri_msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    bin_resps, _ = await client.chat_batch(bin_msgs, max_tokens=16, temperature=0.0, enable_thinking=False)

    rows = []
    for idx, (tr, br) in enumerate(zip(tri_resps, bin_resps)):
        tlbl = _parse_abc(tr.content)
        tprobs, tmass, _ = extract_label_probs_from_logprobs(tr.logprobs_content, ["A", "B", "C"])
        bpred = parse_verdict(br.content)
        bprobs, bmass, _ = extract_label_probs_from_logprobs(br.logprobs_content, ["TRUE", "FALSE"], "<answer>")
        rows.append({
            "row_idx": idx,
            "tri_state": tlbl or "PARSE_FAIL",
            "tri_parse_ok": tlbl is not None,
            "q_est": tprobs["A"],
            "q_fals": tprobs["B"],
            "q_insuff": tprobs["C"],
            "tri_c_tok": tr.c_tok,
            "tri_prompt_tokens": tr.prompt_tokens,
            "bin_pred": int(bpred) if bpred is not None else 0,
            "bin_p_true": bprobs["TRUE"] if bmass > 0 else 0.5,
            "bin_c_tok": br.c_tok,
        })
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    return out_df


def evaluate_tristate(
    df_base: pd.DataFrame,
    df_short: pd.DataFrame,
    is_join: bool,
    cal_fals: Any,
    rate_fals: float,
    tau_fals: float,
    allow_est_early_accept: bool = False,
    tau_est: float = 0.98,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
) -> dict[str, Any]:
    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_base["left_parent_asin"] if is_join else df_base["parent_asin"]).to_numpy()

    # Calibrated P(gold == 0 | q_fals)
    p_false_cal = apply_platt_calibrator(cal_fals, df_short["q_fals"].to_numpy(), default_rate=rate_fals)
    tri_ok = df_short["tri_parse_ok"].to_numpy(dtype=bool)
    early_rej = tri_ok & (df_short["tri_state"].to_numpy() == "B") & (p_false_cal >= tau_fals)
    early_acc = (
        tri_ok & (df_short["tri_state"].to_numpy() == "A") & (df_short["q_est"].to_numpy() >= tau_est)
        if allow_est_early_accept
        else np.zeros(len(df_base), dtype=bool)
    )
    need_full = ~(early_rej | early_acc)

    pred_op = np.where(early_rej, 0, np.where(early_acc, 1, p_base))
    c_op = df_short["tri_c_tok"].to_numpy() + np.where(need_full, c_base, 0.0)

    # Conditional overturn rate on early_rej set: P(gold=1 | early_rej)
    n_rej = int(np.sum(early_rej))
    overturn_fn = int(np.sum(early_rej & (y_true == 1)))
    overturn_rate = overturn_fn / n_rej if n_rej > 0 else 0.0

    boot = paired_cluster_bootstrap(y_true, pred_op, p_base, c_op, c_base, clusters, l_fp, l_fn)
    return {
        "tau_fals": tau_fals,
        "early_reject_rate": n_rej / max(1, len(df_base)),
        "early_accept_rate": float(np.mean(early_acc)),
        "expand_full_rate": float(np.mean(need_full)),
        "overturn_fn_count": overturn_fn,
        "conditional_overturn_rate": overturn_rate,
        "boot": boot,
        "cal_fals_raw": calibration_metrics((y_true == 0).astype(np.int64), df_short["q_fals"].to_numpy()),
        "cal_fals_platt": calibration_metrics((y_true == 0).astype(np.int64), p_false_cal),
    }


def evaluate_binary_short_cascade(
    df_base: pd.DataFrame, df_short: pd.DataFrame, is_join: bool, tau: float, l_fp: float = 1.0, l_fn: float = 1.0
) -> dict[str, Any]:
    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_base["left_parent_asin"] if is_join else df_base["parent_asin"]).to_numpy()

    p_f = 1.0 - df_short["bin_p_true"].to_numpy()
    early_rej = p_f >= tau
    need_full = ~early_rej
    pred_op = np.where(early_rej, 0, p_base)
    c_op = df_short["bin_c_tok"].to_numpy() + np.where(need_full, c_base, 0.0)
    n_rej = int(np.sum(early_rej))
    overturn_fn = int(np.sum(early_rej & (y_true == 1)))
    boot = paired_cluster_bootstrap(y_true, pred_op, p_base, c_op, c_base, clusters, l_fp, l_fn)
    return {
        "tau": tau,
        "early_reject_rate": n_rej / max(1, len(df_base)),
        "overturn_fn_count": overturn_fn,
        "conditional_overturn_rate": overturn_fn / n_rej if n_rej > 0 else 0.0,
        "boot": boot,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q044 (Filter), Q086 (Join p x p)
    # Val: Q045 (Filter), Q088 (Join p x r), Q098 (Join p x r)
    specs = {
        "Q044": (False, "products_sf1000", None),
        "Q086": (True, "products_sf100", "products_sf100"),
        "Q045": (False, "products_sf1000", None),
        "Q088": (True, "products_sf100", "reviews_sf100_strat100"),
        "Q098": (True, "products_sf100", "reviews_sf100_strat100"),
    }
    dev_qids = ["Q044", "Q086"]
    val_qids = ["Q045", "Q088", "Q098"]

    async with SGLangClient(concurrency=32) as client:
        baselines, shorts = {}, {}
        for qid in dev_qids:
            is_j, ls, rs = specs[qid]
            for sp in ["D_train", "D_cal", "V"]:
                baselines[(qid, sp)] = await ensure_baseline(qid, sp, client=client)
                shorts[(qid, sp)] = await run_short_views(qid, sp, is_j, baselines[(qid, sp)], ls, rs, client)
        for qid in val_qids:
            is_j, ls, rs = specs[qid]
            baselines[(qid, "V")] = await ensure_baseline(qid, "V", client=client)
            shorts[(qid, "V")] = await run_short_views(qid, "V", is_j, baselines[(qid, "V")], ls, rs, client)

    # Fit per-query and pooled calibrators on D_train for P(gold == 0 | q_fals)
    per_q_cal = {}
    pool_q, pool_y0 = [], []
    for qid in dev_qids:
        qf = shorts[(qid, "D_train")]["q_fals"].to_numpy()
        y0 = (baselines[(qid, "D_train")]["gold"].to_numpy() == 0).astype(np.int64)
        per_q_cal[qid] = (fit_platt_calibrator(qf, y0), float(np.mean(y0)))
        pool_q.append(qf); pool_y0.append(y0)
    pool_cal = fit_platt_calibrator(np.concatenate(pool_q), np.concatenate(pool_y0))
    pool_rate = float(np.mean(np.concatenate(pool_y0)))

    taus = [0.50, 0.70, 0.85, 0.95, 0.99]
    summary: dict[str, Any] = {"dev": {}, "val_record": {}, "val_query": {}}

    for qid in dev_qids:
        is_j = specs[qid][0]
        cal, rate = per_q_cal[qid]
        summary["dev"][qid] = {
            "tristate": {
                sn: [evaluate_tristate(baselines[(qid, "D_cal")], shorts[(qid, "D_cal")], is_j, cal, rate, t, False, 0.98, lfp, lfn) for t in taus]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            },
            "binary_cascade_tau095": evaluate_binary_short_cascade(baselines[(qid, "D_cal")], shorts[(qid, "D_cal")], is_j, 0.95),
        }
        summary["val_record"][qid] = {
            "tristate": {
                sn: [evaluate_tristate(baselines[(qid, "V")], shorts[(qid, "V")], is_j, cal, rate, t, False, 0.98, lfp, lfn) for t in [0.85, 0.95, 0.99]]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            },
            "binary_cascade_tau095": evaluate_binary_short_cascade(baselines[(qid, "V")], shorts[(qid, "V")], is_j, 0.95),
        }

    for qid in val_qids:
        is_j = specs[qid][0]
        summary["val_query"][qid] = {
            "tristate": {
                sn: [evaluate_tristate(baselines[(qid, "V")], shorts[(qid, "V")], is_j, pool_cal, pool_rate, t, False, 0.98, lfp, lfn) for t in [0.85, 0.95, 0.99]]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            },
            "binary_cascade_tau095": evaluate_binary_short_cascade(baselines[(qid, "V")], shorts[(qid, "V")], is_j, 0.95),
        }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op06 complete! Summary saved to {out_path}")
    for sec, qlist in [("dev", dev_qids), ("val_record", dev_qids), ("val_query", val_qids)]:
        for qid in qlist:
            print(f"\n=== {sec.upper()} {qid} (balanced) ===")
            for g in summary[sec][qid]["tristate"]["balanced"]:
                b = g["boot"]
                print(
                    f"  tau={g['tau_fals']:.2f} rej={g['early_reject_rate']:.3f} overturn={g['conditional_overturn_rate']:.3f} (FN={g['overturn_fn_count']}) "
                    f"dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}"
                )
            bc = summary[sec][qid]["binary_cascade_tau095"]
            print(f"  [BinCascade tau=0.95] rej={bc['early_reject_rate']:.3f} overturn={bc['conditional_overturn_rate']:.3f} dLoss={bc['boot']['delta_loss']:+.4f} cost_ratio={bc['boot']['cost_ratio']:.3f}")


if __name__ == "__main__":
    asyncio.run(run_all())

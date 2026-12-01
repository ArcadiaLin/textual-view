"""Operator 13: Query-Level Rule Compilation (13a Executable Python Filter/Prefilter) & Rubric Generation (13b)."""
from __future__ import annotations

import asyncio
import json
import re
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
    render_field_value,
)
from ..llm import SGLangClient
from ..metrics import (
    LOSS_SCENARIOS,
    compute_binary_metrics,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op13_rule_compilation"

SYSTEM_RULE_COMPILE = (
    "You are a database query compiler. Given a semantic query condition and 5 sample records, "
    "write a safe, self-contained Python function `def prefilter(fields: dict) -> str:` "
    "that returns one of three strings:\n"
    "  'ACCEPT' = definitely satisfies the condition (only if 100% certain by exact parsing)\n"
    "  'REJECT' = definitely CANNOT satisfy the condition (necessary condition failed)\n"
    "  'UNKNOWN' = uncertain, send to LLM judge\n\n"
    "Rules:\n"
    "1. Only use Python standard library (`re`, `json`, `math`). No I/O, no imports outside `re`/`json`/`math`.\n"
    "2. For Filter queries, `fields` maps column_name -> rendered string value.\n"
    "   For Join queries, `fields` maps 'left_<col>' and 'right_<col>' -> rendered string value.\n"
    "3. Be CONSERVATIVE: if a necessary condition is not clearly parseable, return 'UNKNOWN' to avoid false negatives.\n"
    "4. Output ONLY a concise ```python ... ``` code block (<= 40 lines, NO verbose comments) defining `def prefilter(fields: dict) -> str:`."
)


def extract_python_code(text: str) -> str | None:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else text.strip()
    if "def prefilter" not in code:
        return None
    return code


def compile_safe_prefilter(code: str):
    """Compile LLM-generated prefilter in a restricted namespace (re, json, math only)."""
    import math
    allowed_mods = {"re": re, "json": json, "math": math}

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in allowed_mods:
            return allowed_mods[name]
        raise ImportError(f"Import of {name} not allowed")

    safe_globals = {
        "__builtins__": {
            "__import__": safe_import,
            "len": len, "str": str, "int": int, "float": float, "bool": bool,
            "list": list, "dict": dict, "set": set, "tuple": tuple,
            "any": any, "all": all, "min": min, "max": max, "sum": sum,
            "abs": abs, "round": round, "sorted": sorted, "enumerate": enumerate,
            "range": range, "zip": zip, "isinstance": isinstance, "None": None,
            "True": True, "False": False, "ValueError": ValueError, "TypeError": TypeError,
            "KeyError": KeyError, "Exception": Exception,
        },
        "re": re,
        "json": json,
        "math": math,
    }
    ns: dict[str, Any] = {}
    exec(code, safe_globals, ns)
    fn = ns.get("prefilter")
    if not callable(fn):
        raise ValueError("prefilter not callable")
    return fn


def build_row_fields_dict(q: dict, is_join: bool, row_l: pd.Series, row_r: pd.Series | None = None) -> dict[str, str]:
    if not is_join:
        cols = extract_filter_columns(q)
        return {c: render_field_value(c, row_l[c]) for c in cols}
    else:
        _, l_cols, _, r_cols = extract_join_columns(q)
        d = {f"left_{c}": render_field_value(c, row_l[c]) for c in l_cols}
        for c in r_cols:
            d[f"right_{c}"] = render_field_value(c, row_r[c])
        return d


async def compile_and_gate_rule(
    qid: str,
    is_join: bool,
    df_val_gate: pd.DataFrame,
    left_slice: str,
    right_slice: str | None,
    client: SGLangClient,
    gate_n: int = 80,
    max_gate_err: float = 0.015,
) -> dict[str, Any]:
    """13a: Compile rule using 5 unlabeled sample records, then gate it on `gate_n` paid Qwen3.5-9B labels (NEVER gold!)."""
    cache_path = OP_DIR / f"compiled_{qid}.json"
    q = load_queries()[qid]
    df_l = load_slice(left_slice).set_index("doc_id")
    df_r = load_slice(right_slice).set_index("doc_id") if right_slice else None

    if cache_path.exists():
        comp = json.loads(cache_path.read_text())
    else:
        # Take 5 representative unlabeled samples from df_val_gate
        sample_idxs = np.linspace(0, len(df_val_gate) - 1, 5, dtype=int).tolist()
        sample_blocks = []
        for si, idx in enumerate(sample_idxs):
            r = df_val_gate.iloc[idx]
            fd = build_row_fields_dict(
                q, is_join,
                df_l.loc[r["left_doc_id"] if is_join else r["doc_id"]],
                df_r.loc[r["right_doc_id"]] if is_join else None,
            )
            sample_blocks.append(f"Sample {si+1}: {json.dumps(fd, ensure_ascii=False)[:600]}")

        cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", q["filter"])
        prompt = (
            f"[Query ID: {qid} | Type: {'Join' if is_join else 'Filter'}]\n"
            f"[Condition]\n{cond}\n\n"
            f"[5 Unlabeled Sample Records (dict keys show exact `fields` input)]\n"
            + "\n".join(sample_blocks)
            + "\n\nWrite `def prefilter(fields: dict) -> str:` returning 'ACCEPT', 'REJECT', or 'UNKNOWN'."
        )
        resp = await client.chat(
            [{"role": "system", "content": SYSTEM_RULE_COMPILE}, {"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.0,
            enable_thinking=False,
            logprobs=False,
        )
        code = extract_python_code(resp.content)
        comp = {
            "qid": qid,
            "code": code,
            "compile_c_tok": resp.c_tok,
            "raw_content": resp.content,
        }
        cache_path.write_text(json.dumps(comp, indent=2))

    # Compile and test on gate_n paid baseline predictions (NEVER gold!)
    compile_ok = False
    fn = None
    compile_err = None
    if comp["code"]:
        try:
            fn = compile_safe_prefilter(comp["code"])
            compile_ok = True
        except Exception as e:
            compile_err = str(e)

    gate_sub = df_val_gate.iloc[: min(gate_n, len(df_val_gate))]
    gate_cost = float(gate_sub["c_tok"].sum())
    gate_disagree = 0
    gate_decided = 0
    runtime_errors = 0
    if compile_ok and fn is not None:
        for r in gate_sub.itertuples(index=False):
            fd = build_row_fields_dict(
                q, is_join,
                df_l.loc[r.left_doc_id if is_join else r.doc_id],
                df_r.loc[r.right_doc_id] if is_join else None,
            )
            try:
                out = str(fn(fd)).strip().upper()
            except Exception:
                out = "UNKNOWN"
                runtime_errors += 1
            if out in ("ACCEPT", "REJECT"):
                gate_decided += 1
                pred_r = 1 if out == "ACCEPT" else 0
                # Gate checks agreement against paid Qwen3.5-9B predictions (NOT gold!)
                if pred_r != int(r.pred):
                    gate_disagree += 1

    gate_err_rate = gate_disagree / max(1, len(gate_sub))
    gate_coverage = gate_decided / max(1, len(gate_sub))
    # Auto-gate rule: enable compiled rule ONLY if compile_ok, coverage >= 0.10, and gate_err_rate <= max_gate_err
    gate_enabled = compile_ok and (gate_coverage >= 0.10) and (gate_err_rate <= max_gate_err)

    return {
        "qid": qid,
        "compile_ok": compile_ok,
        "compile_err": compile_err,
        "compile_c_tok": float(comp["compile_c_tok"]),
        "gate_n": len(gate_sub),
        "gate_c_tok": gate_cost,
        "gate_coverage": gate_coverage,
        "gate_err_vs_small": gate_err_rate,
        "gate_runtime_errors": runtime_errors,
        "gate_enabled": gate_enabled,
        "code": comp["code"],
    }


def evaluate_compiled_rule_on_split(
    qid: str,
    is_join: bool,
    df_base: pd.DataFrame,
    left_slice: str,
    right_slice: str | None,
    compiled_info: dict[str, Any],
    respect_gate: bool = True,
) -> dict[str, Any]:
    q = load_queries()[qid]
    df_l = load_slice(left_slice).set_index("doc_id")
    df_r = load_slice(right_slice).set_index("doc_id") if right_slice else None

    y_true = df_base["gold"].to_numpy(dtype=np.int64)
    p_base = df_base["pred"].to_numpy(dtype=np.int64)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    clusters = (df_base["left_parent_asin"] if is_join else df_base["parent_asin"]).to_numpy()

    h_fixed = compiled_info["compile_c_tok"] + compiled_info["gate_c_tok"]
    use_rule = compiled_info["compile_ok"] and (compiled_info["gate_enabled"] if respect_gate else True)

    t0 = time.perf_counter()
    p_op = p_base.copy()
    need_llm = np.ones(len(df_base), dtype=bool)
    n_acc = 0
    n_rej = 0
    fn_in_rej = 0
    fp_in_acc = 0
    runtime_err = 0

    if use_rule:
        fn = compile_safe_prefilter(compiled_info["code"])
        for idx, r in enumerate(df_base.itertuples(index=False)):
            fd = build_row_fields_dict(
                q, is_join,
                df_l.loc[r.left_doc_id if is_join else r.doc_id],
                df_r.loc[r.right_doc_id] if is_join else None,
            )
            try:
                out = str(fn(fd)).strip().upper()
            except Exception:
                out = "UNKNOWN"
                runtime_err += 1
            if out == "ACCEPT":
                n_acc += 1
                p_op[idx] = 1
                need_llm[idx] = False
                if y_true[idx] == 0:
                    fp_in_acc += 1
            elif out == "REJECT":
                n_rej += 1
                p_op[idx] = 0
                need_llm[idx] = False
                if y_true[idx] == 1:
                    fn_in_rej += 1
    cpu_s = time.perf_counter() - t0

    c_op = (h_fixed / max(1, len(df_base))) + np.where(need_llm, c_base, 0.0)
    boot = paired_cluster_bootstrap(y_true, p_op, p_base, c_op, c_base, clusters)
    return {
        "used_rule": use_rule,
        "cpu_s": cpu_s,
        "h_fixed_c_tok": h_fixed,
        "rule_accept_rate": n_acc / max(1, len(df_base)),
        "rule_reject_rate": n_rej / max(1, len(df_base)),
        "rule_filter_rate": (n_acc + n_rej) / max(1, len(df_base)),
        "fp_in_rule_accept": fp_in_acc,
        "fn_in_rule_reject": fn_in_rej,
        "runtime_errors": runtime_err,
        "boot_balanced": boot,
        "boot_recall_sens": paired_cluster_bootstrap(y_true, p_op, p_base, c_op, c_base, clusters, 1.0, 5.0),
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q010 (rank), Q037 (brand==manufacturer), Q046 (piece count > 50), Q093 (user_id + helpful_vote join)
    # Val: Q036 (before 2010), Q080 (same country of origin), Q088 (cross-text quantity mismatch boundary)
    specs = {
        "Q010": (False, "products_sf1000", None),
        "Q037": (False, "products_sf1000", None),
        "Q046": (False, "products_sf1000", None),
        "Q093": (True, "reviews_sf10", "reviews_sf10"),
        "Q036": (False, "products_sf1000", None),
        "Q080": (True, "products_sf100", "products_sf100"),
        "Q088": (True, "products_sf100", "reviews_sf100_strat100"),
    }
    dev_qids = ["Q010", "Q037", "Q046", "Q093"]
    val_qids = ["Q036", "Q080", "Q088"]

    summary: dict[str, Any] = {"compiled": {}, "dev": {}, "val_record": {}, "val_query": {}}
    async with SGLangClient(concurrency=32) as client:
        for qid in dev_qids:
            is_j, ls, rs = specs[qid]
            sp_dev = "D" if qid == "Q093" else "D_cal"
            b_dev = await ensure_baseline(qid, sp_dev, client=client)
            b_v = await ensure_baseline(qid, "V", client=client)
            comp = await compile_and_gate_rule(qid, is_j, b_dev, ls, rs, client, gate_n=80)
            summary["compiled"][qid] = comp
            summary["dev"][qid] = {
                "gated": evaluate_compiled_rule_on_split(qid, is_j, b_dev, ls, rs, comp, respect_gate=True),
                "ungated": evaluate_compiled_rule_on_split(qid, is_j, b_dev, ls, rs, comp, respect_gate=False),
            }
            summary["val_record"][qid] = {
                "gated": evaluate_compiled_rule_on_split(qid, is_j, b_v, ls, rs, comp, respect_gate=True),
                "ungated": evaluate_compiled_rule_on_split(qid, is_j, b_v, ls, rs, comp, respect_gate=False),
            }

        for qid in val_qids:
            is_j, ls, rs = specs[qid]
            b_v = await ensure_baseline(qid, "V", client=client)
            comp = await compile_and_gate_rule(qid, is_j, b_v, ls, rs, client, gate_n=80)
            summary["compiled"][qid] = comp
            summary["val_query"][qid] = {
                "gated": evaluate_compiled_rule_on_split(qid, is_j, b_v, ls, rs, comp, respect_gate=True),
                "ungated": evaluate_compiled_rule_on_split(qid, is_j, b_v, ls, rs, comp, respect_gate=False),
            }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op13 complete! Summary saved to {out_path}")
    for sec in ["dev", "val_record", "val_query"]:
        print(f"\n=== {sec.upper()} ===")
        for qid, d in summary[sec].items():
            c = summary["compiled"][qid]
            g = d["gated"]
            u = d["ungated"]
            print(
                f"  {qid}: gate={c['gate_enabled']} (cov={c['gate_coverage']:.2f}, g_err={c['gate_err_vs_small']:.3f}) | "
                f"gated: filt={g['rule_filter_rate']:.2f} dLoss={g['boot_balanced']['delta_loss']:+.4f} cost={g['boot_balanced']['cost_ratio']:.3f} | "
                f"ungated: filt={u['rule_filter_rate']:.2f} FN_rej={u['fn_in_rule_reject']} FP_acc={u['fp_in_rule_accept']} dLoss={u['boot_balanced']['delta_loss']:+.4f} cost={u['boot_balanced']['cost_ratio']:.3f}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

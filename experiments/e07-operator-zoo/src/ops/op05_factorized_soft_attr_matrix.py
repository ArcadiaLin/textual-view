"""Operator 5: Factorized Soft Attribute Matrix Choice Operator (O(n) row-level Map -> q_r^T W q_s -> fallback)."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..data import (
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

OP_DIR = RUNS_DIR / "op05_factorized_soft_attr_matrix"

# Fixed attribute schemas per query (explicitly separating structured vs semantic tasks)
ATTR_SCHEMAS: dict[str, dict[str, Any]] = {
    "Q068": {
        "kind": "structured_equality",
        "desc": "Product release / first-available year bucket from Details",
        "labels": ["A", "B", "C", "D", "E", "F", "G", "H"],
        "options": (
            "A = Before 2012\nB = 2012-2014\nC = 2015-2016\nD = 2017-2018\n"
            "E = 2019-2020\nF = 2021-2022\nG = 2023 or later\nH = Year NOT mentioned / Unknown"
        ),
        "unknown_idx": 7,
    },
    "Q080": {
        "kind": "structured_equality",
        "desc": "Country of origin explicitly stated in Details",
        "labels": ["A", "B", "C", "D", "E", "F"],
        "options": (
            "A = USA / United States\nB = China\nC = Japan\nD = Germany / UK / Europe\n"
            "E = Other explicitly named country\nF = Country of origin NOT mentioned / Unknown"
        ),
        "unknown_idx": 5,
    },
    "Q063": {
        "kind": "semantic_asymmetric",
        "desc": "Primary crafting role and domain from Description",
        "labels": ["A", "B", "C", "D", "E", "F", "G"],
        "options": (
            "A = Paper/Card/Sticker/Vinyl Material\nB = Fabric/Yarn/Thread/Bead/Wood/Paint Material\n"
            "C = Cutting/Die/Punch/Knife/Scissors Tool\nD = Painting/Drawing/Brush/Pen/Marker Tool\n"
            "E = Sewing/Knitting/Glue/Crafting Machine or General Tool\n"
            "F = Storage/Organizer/Frame/Display/Light (neither material nor tool)\nG = Other / Unclear"
        ),
        "unknown_idx": 6,
    },
    "Q083": {
        "kind": "semantic_equality",
        "desc": "Primary intended user or profession explicitly mentioned in Description",
        "labels": ["A", "B", "C", "D", "E", "F"],
        "options": (
            "A = Artist / Painter / Illustrator / Designer\nB = Crafter / DIYer / Hobbyist / Maker\n"
            "C = Sewer / Quilter / Knitter / Crocheter\nD = Teacher / Student / Kids / Classroom\n"
            "E = Professional / Woodworker / Model Maker / Jeweler\nF = No specific intended user or profession mentioned"
        ),
        "unknown_idx": 5,
    },
    "Q079": {
        "kind": "semantic_equality",
        "desc": "Primary product type / crafting use case from Features",
        "labels": ["A", "B", "C", "D", "E", "F", "G"],
        "options": (
            "A = Drawing / Coloring / Painting / Art Supplies\nB = Paper Crafts / Scrapbooking / Card Making / Stickers\n"
            "C = Sewing / Fabric / Yarn / Embroidery\nD = Beads / Jewelry / Clay / Resin / Wood Crafts\n"
            "E = Cutting / Adhesives / Tape / Glue / Fasteners\nF = Storage / Organization / Framing / Lighting\nG = Other / Unclear"
        ),
        "unknown_idx": 6,
    },
    "Q082": {
        "kind": "semantic_equality",
        "desc": "Dominant color style or visual finish from Description",
        "labels": ["A", "B", "C", "D", "E", "F"],
        "options": (
            "A = Metallic / Glitter / Shimmer / Glossy / Iridescent\nB = Matte / Natural / Rustic / Wood / Vintage\n"
            "C = Bright / Neon / Vibrant / Multicolor / Rainbow\nD = Pastel / Soft / Neutral / White / Clear / Transparent\n"
            "E = Dark / Black / Monochrome / Solid Classic\nF = No clear color style or visual finish described"
        ),
        "unknown_idx": 5,
    },
}

SYSTEM_ATTR = (
    "You are a precise attribute classifier for a single product record.\n"
    "Rely strictly on the provided fields. Output ONLY a single uppercase letter corresponding to the best-fitting category."
)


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


async def extract_row_attributes(qid: str, split: str, client: SGLangClient) -> tuple[pd.DataFrame, float]:
    cache_path = OP_DIR / f"attrs_{qid}_{split}.parquet"
    meta_path = OP_DIR / f"attrs_{qid}_{split}.meta.json"
    if cache_path.exists() and meta_path.exists():
        return pd.read_parquet(cache_path), float(json.loads(meta_path.read_text())["wall_s"])

    q = load_queries()[qid]
    schema = ATTR_SCHEMAS[qid]
    splits = load_splits()
    doc_ids = sorted(splits["doc_ids"]["products_sf100"][split])
    df_p = load_slice("products_sf100").set_index("doc_id")
    _, l_cols, _, r_cols = extract_join_columns(q)
    cols = list(dict.fromkeys(l_cols + r_cols))

    msgs = []
    for d in doc_ids:
        prompt = (
            f"[Attribute Task]\nClassify this product by: {schema['desc']}\n\n"
            f"[Record Fields]\n{format_record_fields(cols, df_p.loc[d])}\n\n"
            f"[Categories]\n{schema['options']}\n\n"
            f"Output ONLY a single letter from: {', '.join(schema['labels'])}."
        )
        msgs.append([
            {"role": "system", "content": SYSTEM_ATTR},
            {"role": "user", "content": prompt},
        ])
    resps, wall_s = await client.chat_batch(msgs, max_tokens=4, temperature=0.0, enable_thinking=False)
    rows = []
    for d, resp in zip(doc_ids, resps):
        lbl = _parse_letter(resp.content, schema["labels"])
        probs, mass, _ = extract_label_probs_from_logprobs(resp.logprobs_content, schema["labels"])
        row_d: dict[str, Any] = {
            "doc_id": d,
            "pred_attr": lbl or "PARSE_FAIL",
            "parse_ok": lbl is not None,
            "valid_mass": float(mass),
            "c_tok": resp.c_tok,
            "prompt_tokens": resp.prompt_tokens,
            "q_vec_json": json.dumps([probs[ch] for ch in schema["labels"]]),
        }
        rows.append(row_d)
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps({"qid": qid, "split": split, "n_rows": len(out_df), "wall_s": wall_s}, indent=2))
    return out_df, wall_s


def fit_W_matrix(
    df_attrs: pd.DataFrame,
    df_base: pd.DataFrame,
    k_dim: int,
    sample_n: int | None = None,
    label_col: str = "gold",
    seed: int = 20261130,
) -> tuple[np.ndarray, float]:
    """Fit soft attribute compatibility matrix W(a, b) using soft-count MLE with Laplace smoothing.
    For online profiling on V-query, label_col MUST be 'pred' (paid Qwen3.5-9B calls), NEVER 'gold'.
    """
    q_map = {r.doc_id: np.array(json.loads(r.q_vec_json), dtype=np.float64) for r in df_attrs.itertuples(index=False)}
    sub = df_base
    prof_cost = 0.0
    if sample_n is not None and sample_n < len(df_base):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(df_base), size=sample_n, replace=False)
        sub = df_base.iloc[idx]
        prof_cost = float(sub["c_tok"].sum())

    # Soft sufficient statistics: num[a,b] = sum y_ij q_i(a) q_j(b), den[a,b] = sum q_i(a) q_j(b)
    num = np.zeros((k_dim, k_dim), dtype=np.float64)
    den = np.zeros((k_dim, k_dim), dtype=np.float64)
    y_vals = sub[label_col].to_numpy(dtype=np.int64)
    prior_rate = max(0.01, float(np.mean(y_vals)))
    for r, yv in zip(sub.itertuples(index=False), y_vals):
        qi = q_map[r.left_doc_id]
        qj = q_map[r.right_doc_id]
        outer = np.outer(qi, qj)
        den += outer
        if yv == 1:
            num += outer
    alpha = 2.0  # Laplace smoothing strength
    W = (num + alpha * prior_rate) / (den + alpha)
    return W, prof_cost


def default_prior_W(qid: str) -> np.ndarray:
    """Zero-cost domain-prior compatibility matrix W (diagonal for equality, material->tool block for Q063)."""
    schema = ATTR_SCHEMAS[qid]
    k = len(schema["labels"])
    unk = schema["unknown_idx"]
    W = np.full((k, k), 0.02, dtype=np.float64)
    if schema["kind"] in ("structured_equality", "semantic_equality"):
        for i in range(k):
            if i != unk:
                W[i, i] = 0.85
        W[unk, :] = 0.01
        W[:, unk] = 0.01
    elif qid == "Q063":
        # Materials (A=0, B=1) -> Tools (C=2, D=3, E=4)
        W[0, 2] = 0.70; W[0, 3] = 0.45; W[0, 4] = 0.50
        W[1, 2] = 0.35; W[1, 3] = 0.55; W[1, 4] = 0.65
    return W


def evaluate_soft_matrix(
    df_attrs: pd.DataFrame,
    df_base: pd.DataFrame,
    W: np.ndarray,
    calibrator: Any,
    default_rate: float,
    tau: float,
    prof_cost: float = 0.0,
    l_fp: float = 1.0,
    l_fn: float = 1.0,
    hard_mode: bool = False,
) -> dict[str, Any]:
    t_cpu0 = time.perf_counter()
    q_map = {r.doc_id: np.array(json.loads(r.q_vec_json), dtype=np.float64) for r in df_attrs.itertuples(index=False)}
    if hard_mode:
        for d, qv in list(q_map.items()):
            oh = np.zeros_like(qv)
            oh[int(np.argmax(qv))] = 1.0
            q_map[d] = oh

    # Compute q_r^T W q_s for all pairs
    scores = np.empty(len(df_base), dtype=np.float64)
    for idx, r in enumerate(df_base.itertuples(index=False)):
        scores[idx] = float(q_map[r.left_doc_id] @ W @ q_map[r.right_doc_id])
    cpu_s = time.perf_counter() - t_cpu0

    p_cal = apply_platt_calibrator(calibrator, scores, default_rate=default_rate)
    conf = np.maximum(p_cal, 1.0 - p_cal)
    need_fb = conf < tau
    thresh = l_fp / (l_fp + l_fn)
    pred_op = np.where(need_fb, df_base["pred"].to_numpy(), (p_cal >= thresh).astype(np.int64))

    h_build = float(df_attrs["c_tok"].sum())
    h_total = h_build + prof_cost
    n_pairs = len(df_base)
    c_base = df_base["c_tok"].to_numpy(dtype=np.float64)
    c_op = (h_total / max(1, n_pairs)) + np.where(need_fb, c_base, 0.0)

    boot = paired_cluster_bootstrap(
        df_base["gold"].to_numpy(), pred_op, df_base["pred"].to_numpy(), c_op, c_base,
        df_base["left_parent_asin"].to_numpy(), l_fp=l_fp, l_fn=l_fn
    )
    m_op = compute_binary_metrics(df_base["gold"].to_numpy(), pred_op, l_fp, l_fn)
    m_bs = compute_binary_metrics(df_base["gold"].to_numpy(), df_base["pred"].to_numpy(), l_fp, l_fn)
    return {
        "tau": tau,
        "hard_mode": hard_mode,
        "h_build_c_tok": h_build,
        "h_prof_c_tok": prof_cost,
        "cpu_s": cpu_s,
        "fallback_rate": float(np.mean(need_fb)),
        "metrics_op": m_op,
        "metrics_base": m_bs,
        "boot": boot,
        "cal_raw": calibration_metrics(df_base["gold"].to_numpy(), scores),
        "cal_cal": calibration_metrics(df_base["gold"].to_numpy(), p_cal),
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    dev_qids = ["Q068", "Q063", "Q083"]
    val_qids = ["Q080", "Q079", "Q082"]

    async with SGLangClient(concurrency=32) as client:
        baselines: dict[tuple[str, str], pd.DataFrame] = {}
        attrs: dict[tuple[str, str], pd.DataFrame] = {}
        for qid in dev_qids:
            for sp in ["D_train", "D_cal", "V"]:
                baselines[(qid, sp)] = await ensure_baseline(qid, sp, client=client)
                attrs[(qid, sp)], _ = await extract_row_attributes(qid, sp, client=client)
        for qid in val_qids:
            baselines[(qid, "V")] = await ensure_baseline(qid, "V", client=client)
            attrs[(qid, "V")], _ = await extract_row_attributes(qid, "V", client=client)

    summary: dict[str, Any] = {"dev": {}, "val_record": {}, "val_query": {}, "scale_amortization": {}}
    taus = [0.50, 0.70, 0.85, 0.95, 0.99]

    # Dev: fit W and calibrator on D_train, evaluate on D_cal (soft vs hard) and V-record
    for qid in dev_qids:
        k_dim = len(ATTR_SCHEMAS[qid]["labels"])
        W_fit, _ = fit_W_matrix(attrs[(qid, "D_train")], baselines[(qid, "D_train")], k_dim)
        # Fit Platt calibrator on D_train scores
        q_map_tr = {r.doc_id: np.array(json.loads(r.q_vec_json), dtype=np.float64) for r in attrs[(qid, "D_train")].itertuples(index=False)}
        s_tr = np.array([float(q_map_tr[r.left_doc_id] @ W_fit @ q_map_tr[r.right_doc_id]) for r in baselines[(qid, "D_train")].itertuples(index=False)])
        y_tr = baselines[(qid, "D_train")]["gold"].to_numpy()
        cal = fit_platt_calibrator(s_tr, y_tr)
        rate = float(np.mean(y_tr))

        summary["dev"][qid] = {
            "W_fit": W_fit.tolist(),
            "soft_grid": {
                sn: [evaluate_soft_matrix(attrs[(qid, "D_cal")], baselines[(qid, "D_cal")], W_fit, cal, rate, t, 0.0, lfp, lfn, False) for t in taus]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            },
            "hard_tau095": evaluate_soft_matrix(attrs[(qid, "D_cal")], baselines[(qid, "D_cal")], W_fit, cal, rate, 0.95, 0.0, 1.0, 1.0, True),
        }

        summary["val_record"][qid] = {
            sn: [evaluate_soft_matrix(attrs[(qid, "V")], baselines[(qid, "V")], W_fit, cal, rate, t, 0.0, lfp, lfn, False) for t in [0.85, 0.95, 0.99]]
            for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
        }

        # Scale amortization on independent subsets of V (n in {10, 20, 40})
        v_docs = sorted(attrs[(qid, "V")]["doc_id"].tolist())
        scale_rows = []
        for n_sub in [10, 20, 40]:
            sub_docs = set(v_docs[:n_sub])
            a_sub = attrs[(qid, "V")][attrs[(qid, "V")]["doc_id"].isin(sub_docs)]
            b_sub = baselines[(qid, "V")][
                baselines[(qid, "V")]["left_doc_id"].isin(sub_docs) & baselines[(qid, "V")]["right_doc_id"].isin(sub_docs)
            ]
            ev = evaluate_soft_matrix(a_sub, b_sub, W_fit, cal, rate, 0.95, 0.0, 1.0, 1.0, False)
            scale_rows.append({
                "n": n_sub,
                "N_pairs": len(b_sub),
                "h_build": ev["h_build_c_tok"],
                "fallback_rate": ev["fallback_rate"],
                "cost_ratio": ev["boot"]["cost_ratio"],
                "delta_loss": ev["boot"]["delta_loss"],
                "delta_loss_ci95": ev["boot"]["delta_loss_ci95"],
            })
        summary["scale_amortization"][qid] = scale_rows

    # V-query (Q080, Q079, Q082): zero-cost domain prior W vs paid online profiling W (m=150 pairs from V, fully billed!)
    for qid in val_qids:
        k_dim = len(ATTR_SCHEMAS[qid]["labels"])
        W_prior = default_prior_W(qid)
        # Paid online profiling: sample 150 pairs using Qwen3.5-9B pairwise predictions (NEVER gold!) billed into h_prof
        W_prof, prof_cost = fit_W_matrix(
            attrs[(qid, "V")], baselines[(qid, "V")], k_dim, sample_n=150, label_col="pred", seed=20261130
        )
        q_map_v = {r.doc_id: np.array(json.loads(r.q_vec_json), dtype=np.float64) for r in attrs[(qid, "V")].itertuples(index=False)}
        rng = np.random.default_rng(20261130)
        p_idx = rng.choice(len(baselines[(qid, "V")]), size=150, replace=False)
        sub_p = baselines[(qid, "V")].iloc[p_idx]
        s_p = np.array([float(q_map_v[r.left_doc_id] @ W_prof @ q_map_v[r.right_doc_id]) for r in sub_p.itertuples(index=False)])
        cal_p = fit_platt_calibrator(s_p, sub_p["pred"].to_numpy())
        rate_p = float(sub_p["pred"].mean())

        summary["val_query"][qid] = {
            "prior_W_no_cal": [
                evaluate_soft_matrix(attrs[(qid, "V")], baselines[(qid, "V")], W_prior, None, 0.5, t, 0.0, 1.0, 1.0, False)
                for t in [0.85, 0.95]
            ],
            "paid_prof150_W": {
                sn: [
                    evaluate_soft_matrix(attrs[(qid, "V")], baselines[(qid, "V")], W_prof, cal_p, rate_p, t, prof_cost, lfp, lfn, False)
                    for t in [0.85, 0.95, 0.99]
                ]
                for sn, (lfp, lfn) in LOSS_SCENARIOS.items()
            },
        }

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op05 complete! Summary saved to {out_path}")
    for qid in dev_qids:
        print(f"\n=== DEV D_cal {qid} (balanced) ===")
        for g in summary["dev"][qid]["soft_grid"]["balanced"]:
            b = g["boot"]
            print(f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}")
        h = summary["dev"][qid]["hard_tau095"]
        print(f"  [HARD tau=0.95] fb={h['fallback_rate']:.3f} dLoss={h['boot']['delta_loss']:+.4f} cost_ratio={h['boot']['cost_ratio']:.3f}")
    for qid in val_qids:
        print(f"\n=== VAL-QUERY {qid} (V, paid prof=150, balanced) ===")
        for g in summary["val_query"][qid]["paid_prof150_W"]["balanced"]:
            b = g["boot"]
            print(f"  tau={g['tau']:.2f} fb={g['fallback_rate']:.3f} dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost_ratio={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}")


if __name__ == "__main__":
    asyncio.run(run_all())

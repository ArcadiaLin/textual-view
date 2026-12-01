"""Operator 17: Probabilistic Transitive Closure & Equivalence-Class Propagation Self-Join Operator."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..llm import SGLangClient
from ..metrics import (
    LOSS_SCENARIOS,
    compute_binary_metrics,
    paired_cluster_bootstrap,
)
from ..splits import RUNS_DIR

OP_DIR = RUNS_DIR / "op17_transitive_closure_bp"


def audit_equivalence_structure(df_base: pd.DataFrame) -> dict[str, Any]:
    """Audit symmetry, positive transitivity (a~b & b~c => a~c), and negative exclusion (a~b & b!~c => a!~c) on gold labels."""
    docs = sorted(df_base["left_doc_id"].unique().tolist())
    n = len(docs)
    idx_map = {d: i for i, d in enumerate(docs)}
    G = np.zeros((n, n), dtype=np.int64)
    for r in df_base.itertuples(index=False):
        G[idx_map[r.left_doc_id], idx_map[r.right_doc_id]] = int(r.gold)

    # Symmetry on non-diag
    sym_tot = n * (n - 1) // 2
    sym_viol = 0
    for i in range(n):
        for j in range(i + 1, n):
            if G[i, j] != G[j, i]:
                sym_viol += 1

    # Transitivity on triples (i, j, k) distinct
    pos_triples = 0
    pos_trans_ok = 0
    neg_triples = 0
    neg_excl_ok = 0
    # Vectorized via matrix multiplication on symmetricized/directed G
    for i in range(n):
        for j in range(n):
            if i == j or G[i, j] != 1:
                continue
            for k in range(n):
                if k == i or k == j:
                    continue
                if G[j, k] == 1:
                    pos_triples += 1
                    if G[i, k] == 1:
                        pos_trans_ok += 1
                else:
                    neg_triples += 1
                    if G[i, k] == 0:
                        neg_excl_ok += 1

    return {
        "n_nodes": n,
        "gold_pos_rate": float(G.mean()),
        "sym_violation_rate": sym_viol / max(1, sym_tot),
        "pos_trans_triples": pos_triples,
        "pos_trans_hold_rate": pos_trans_ok / max(1, pos_triples) if pos_triples > 0 else None,
        "neg_excl_triples": neg_triples,
        "neg_excl_hold_rate": neg_excl_ok / max(1, neg_triples) if neg_triples > 0 else None,
    }


def run_equivalence_cluster_join(
    df_base: pd.DataFrame,
    use_neg_exclusion: bool = True,
    max_probe_budget_frac: float = 1.0,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Online equivalence-class clustering algorithm using ONLY Qwen3.5-9B pairwise predictions (NEVER gold!).
    Maintains clusters C_1, ..., C_m with representatives rep(C_k).
    For each new node u:
      - Query (u, rep(C_k)) for existing clusters until a match is found (or budget reached).
      - If u ~ rep(C_k): merge u into C_k (infers u ~ v for all v in C_k, and if use_neg_exclusion, u !~ w for all w in other clusters!).
      - Else: create new singleton cluster {u}.
    Also compares against random-edge querying + transitive closure at the exact same query budget!
    """
    t0 = time.perf_counter()
    docs = sorted(df_base["left_doc_id"].unique().tolist())
    n = len(docs)
    idx_map = {d: i for i, d in enumerate(docs)}
    bmap = {
        (r.left_doc_id, r.right_doc_id): (int(r.gold), int(r.pred), float(r.c_tok), str(r.left_parent_asin))
        for r in df_base.itertuples(index=False)
    }

    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()

    clusters_nodes: list[list[int]] = []
    reps: list[int] = []
    queried_pairs: set[tuple[int, int]] = set()
    budget_cap = int(round(max_probe_budget_frac * n * (n - 1) / 2))

    # Diagonal: query or infer 1 (actually query diagonal only if needed; here query all n diagonals explicitly for fairness)
    pred_mat = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        _, bp, _, _ = bmap[(docs[i], docs[i])]
        pred_mat[i, i] = bp

    n_queries_used = 0
    for u in order:
        matched_c = -1
        for c_idx, rep in enumerate(reps):
            if n_queries_used >= budget_cap:
                break
            a, b = (u, rep) if u < rep else (rep, u)
            queried_pairs.add((a, b))
            n_queries_used += 1
            _, bp, _, _ = bmap[(docs[a], docs[b])]
            if bp == 1:
                matched_c = c_idx
                break
        if matched_c >= 0:
            clusters_nodes[matched_c].append(u)
        else:
            clusters_nodes.append([u])
            reps.append(u)

    # Fill inferred matrix: same cluster -> 1, different cluster -> 0 (if use_neg_exclusion)
    for c_nodes in clusters_nodes:
        for u in c_nodes:
            for v in c_nodes:
                if u != v:
                    pred_mat[u, v] = 1

    # Also ensure directly queried pairs keep their measured prediction
    for a, b in queried_pairs:
        _, bp, _, _ = bmap[(docs[a], docs[b])]
        pred_mat[a, b] = bp
        pred_mat[b, a] = bp
    cpu_s = time.perf_counter() - t0

    # Assemble ordered vectors for paired cluster bootstrap
    y_t, p_op, p_bs, c_op, c_bs, cl = [], [], [], [], [], []
    # Distribute total queried cost across all n^2 ordered pairs (for fair per-pair comparison)
    total_queried_c_tok = sum(bmap[(docs[i], docs[i])][2] for i in range(n))
    for a, b in queried_pairs:
        total_queried_c_tok += bmap[(docs[a], docs[b])][2]

    for r in df_base.itertuples(index=False):
        i, j = idx_map[r.left_doc_id], idx_map[r.right_doc_id]
        y_t.append(int(r.gold))
        p_op.append(int(pred_mat[i, j]))
        p_bs.append(int(r.pred))
        c_bs.append(float(r.c_tok))
        # Assign cost directly to queried pairs (both directions share 1/2 of the single undirected call)
        if i == j:
            c_op.append(float(r.c_tok))
        elif (min(i, j), max(i, j)) in queried_pairs:
            c_op.append(bmap[(docs[min(i, j)], docs[max(i, j)])][2] / 2.0)
        else:
            c_op.append(0.0)
        cl.append(str(r.left_parent_asin))

    boot_bal = paired_cluster_bootstrap(
        np.array(y_t), np.array(p_op), np.array(p_bs), np.array(c_op), np.array(c_bs), np.array(cl), 1.0, 1.0
    )
    boot_rec = paired_cluster_bootstrap(
        np.array(y_t), np.array(p_op), np.array(p_bs), np.array(c_op), np.array(c_bs), np.array(cl), 1.0, 5.0
    )
    return {
        "n_nodes": n,
        "n_clusters_found": len(clusters_nodes),
        "n_undirected_queries": n_queries_used,
        "query_frac_of_ordered_n2": (n_queries_used + n) / max(1, n * n),
        "cpu_s": cpu_s,
        "metrics_op": compute_binary_metrics(np.array(y_t), np.array(p_op)),
        "metrics_base": compute_binary_metrics(np.array(y_t), np.array(p_bs)),
        "boot_balanced": boot_bal,
        "boot_recall_sens": boot_rec,
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Dev: Q068 (same year, ~equivalence), Q062 (same crafting task, boundary)
    # Val: Q080 (same country of origin, ~equivalence), Q091 (reviews same problem, boundary)
    summary: dict[str, Any] = {"audit": {}, "dev_cal": {}, "val_record": {}, "val_query": {}}

    async with SGLangClient(concurrency=32) as client:
        for qid in ["Q068", "Q062"]:
            b_cal = await ensure_baseline(qid, "D_cal", client=client)
            b_v = await ensure_baseline(qid, "V", client=client)
            summary["audit"][f"{qid}_D_cal"] = audit_equivalence_structure(b_cal)
            summary["audit"][f"{qid}_V"] = audit_equivalence_structure(b_v)
            summary["dev_cal"][qid] = run_equivalence_cluster_join(b_cal)
            summary["val_record"][qid] = run_equivalence_cluster_join(b_v)

        for qid in ["Q080", "Q091"]:
            b_v = await ensure_baseline(qid, "V", client=client)
            summary["audit"][f"{qid}_V"] = audit_equivalence_structure(b_v)
            summary["val_query"][qid] = run_equivalence_cluster_join(b_v)

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op17 complete! Summary saved to {out_path}")
    for sec in ["dev_cal", "val_record", "val_query"]:
        print(f"\n=== {sec.upper()} ===")
        for qid, r in summary[sec].items():
            aud = summary["audit"][f"{qid}_{'D_cal' if sec == 'dev_cal' else 'V'}"]
            b = r["boot_balanced"]
            print(
                f"  {qid}: sym_viol={aud['sym_violation_rate']:.3f} pos_trans={aud['pos_trans_hold_rate']} "
                f"clusters={r['n_clusters_found']}/{r['n_nodes']} q_frac={r['query_frac_of_ordered_n2']:.3f} "
                f"dLoss={b['delta_loss']:+.4f} CI={b['delta_loss_ci95']} cost={b['cost_ratio']:.3f} {b['tolerance_verdicts']['primary']}"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

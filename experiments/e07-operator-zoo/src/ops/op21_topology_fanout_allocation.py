"""Operator 21: Topology Fanout-Weight-Aware Hybrid-Scale Allocation Operator on Derived Multi-Table Joins."""
from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd

from ..baseline import ensure_baseline
from ..llm import SGLangClient
from ..metrics import compute_binary_metrics
from ..splits import DERIVED_TASKS, RUNS_DIR, load_splits
from .op19_confusion_matrix_model_selection import ensure_strong_thinking

OP_DIR = RUNS_DIR / "op21_topology_fanout_allocation"


def _build_edge_dict(df: pd.DataFrame, pred_col: str) -> dict[tuple[str, str], int]:
    return {(r.left_doc_id, r.right_doc_id): int(getattr(r, pred_col)) for r in df.itertuples(index=False)}


def eval_multi_table_task(
    task_name: str,
    edge_dfs: dict[str, pd.DataFrame],
    budget_fracs: list[float] = [0.0, 0.15, 0.30, 0.50, 1.0],
) -> dict[str, Any]:
    """Evaluate final multi-table output tuple F1 & Loss under:
    - uniform_small (frac=0)
    - uniform_strong (frac=1)
    - uncertainty_only (prioritize edges with lowest small-model confidence)
    - fanout_estimated (prioritize edges by small-model estimated fanout weight w_hat * uncertainty, zero gold leakage!)
    - fanout_oracle (upper bound using true gold fanout weights)
    """
    spec = DERIVED_TASKS[task_name]
    edges_spec = spec["edges"]  # e.g. [("Q063", "A", "B"), ("Q062", "B", "C")]

    # Build node sets from the common subset present in edge_dfs
    # Note: we restrict each edge to the first 15 nodes (225 pairs per edge -> 15^3 = 3,375 triples!) so all edges have full strong_thinking coverage!
    docs_by_var: dict[str, list[str]] = {}
    for qid, v1, v2 in edges_spec:
        df = edge_dfs[qid]
        l_docs = sorted(df["left_doc_id"].unique().tolist())
        r_docs = sorted(df["right_doc_id"].unique().tolist())
        docs_by_var[v1] = sorted(set(docs_by_var.get(v1, l_docs)) & set(l_docs)) if v1 in docs_by_var else l_docs
        docs_by_var[v2] = sorted(set(docs_by_var.get(v2, r_docs)) & set(r_docs)) if v2 in docs_by_var else r_docs

    # Build edge tables restricted to docs_by_var
    e_tables: dict[int, pd.DataFrame] = {}
    for e_idx, (qid, v1, v2) in enumerate(edges_spec):
        df = edge_dfs[qid]
        sub = df[df["left_doc_id"].isin(docs_by_var[v1]) & df["right_doc_id"].isin(docs_by_var[v2])].copy()
        e_tables[e_idx] = sub.reset_index(drop=True)

    # Enumerate all candidate output tuples (var0, var1, var2)
    vars_order = list(dict.fromkeys([v for _, v1, v2 in edges_spec for v in (v1, v2)]))
    assert len(vars_order) == 3, f"Expected 3-table task, got {vars_order}"
    v0, v1, v2 = vars_order
    # Precompute gold & small & strong edge lookup maps
    g_maps = {i: _build_edge_dict(e_tables[i], "gold") for i in e_tables}
    s_maps = {i: _build_edge_dict(e_tables[i], "pred") for i in e_tables}
    t_maps = {i: _build_edge_dict(e_tables[i], "strong_pred") for i in e_tables}

    # Compute exact gold triples
    gold_triples = set()
    for a in docs_by_var[v0]:
        for b in docs_by_var[v1]:
            for c in docs_by_var[v2]:
                bind = {v0: a, v1: b, v2: c}
                if all(g_maps[i][(bind[u], bind[w])] == 1 for i, (_, u, w) in enumerate(edges_spec)):
                    gold_triples.add((a, b, c))

    n_all_triples = len(docs_by_var[v0]) * len(docs_by_var[v1]) * len(docs_by_var[v2])

    # Compute fanout weight w_e for each candidate edge e:
    # Estimated w_hat_e: count of matching partner edges in small-model graph (100% observable, zero gold leakage!)
    # Oracle w_star_e: count of matching partner edges in gold graph
    def compute_edge_weights(maps_dict: dict[int, dict[tuple[str, str], int]]) -> list[tuple[int, str, str, float, float, float]]:
        # Returns list of (e_idx, u_doc, w_doc, weight, uncertainty, extra_cost)
        items = []
        # Precompute node degrees in each edge
        out_deg = {}
        in_deg = {}
        for i in maps_dict:
            od: dict[str, int] = {}
            ind: dict[str, int] = {}
            for (u, w), val in maps_dict[i].items():
                if val == 1:
                    od[u] = od.get(u, 0) + 1
                    ind[w] = ind.get(w, 0) + 1
            out_deg[i] = od
            in_deg[i] = ind

        for i, (qid, u_var, w_var) in enumerate(edges_spec):
            df = e_tables[i]
            for r in df.itertuples(index=False):
                # Fanout weight = sum of degrees of shared join variables in OTHER edges
                w_val = 1.0
                for j, (_, u2, w2) in enumerate(edges_spec):
                    if j == i:
                        continue
                    deg_j = 0
                    if u_var == u2:
                        deg_j += out_deg[j].get(r.left_doc_id, 0)
                    elif u_var == w2:
                        deg_j += in_deg[j].get(r.left_doc_id, 0)
                    if w_var == u2:
                        deg_j += out_deg[j].get(r.right_doc_id, 0)
                    elif w_var == w2:
                        deg_j += in_deg[j].get(r.right_doc_id, 0)
                    w_val += deg_j
                unc = 1.0 - max(float(r.p_true_raw), 1.0 - float(r.p_true_raw))
                items.append((i, r.left_doc_id, r.right_doc_id, w_val, unc, float(r.strong_c_tok)))
        return items

    items_est = compute_edge_weights(s_maps)
    items_ora = compute_edge_weights(g_maps)
    total_edges = len(items_est)
    total_small_cost = sum(float(e_tables[i]["c_tok"].sum()) for i in e_tables)
    total_strong_cost = sum(float(e_tables[i]["strong_c_tok"].sum()) for i in e_tables)

    def eval_strategy(ranked_indices: list[int], frac: float) -> dict[str, Any]:
        k_up = int(round(frac * total_edges))
        up_set = set(ranked_indices[:k_up])
        # Build hybrid edge maps
        h_maps = {i: dict(s_maps[i]) for i in s_maps}
        extra_cost = 0.0
        for idx in up_set:
            i, u, w, _, _, sc = items_est[idx]
            h_maps[i][(u, w)] = t_maps[i][(u, w)]
            extra_cost += sc
        pred_triples = set()
        for a in docs_by_var[v0]:
            for b in docs_by_var[v1]:
                for c in docs_by_var[v2]:
                    bind = {v0: a, v1: b, v2: c}
                    if all(h_maps[i][(bind[u], bind[w])] == 1 for i, (_, u, w) in enumerate(edges_spec)):
                        pred_triples.add((a, b, c))
        tp = len(gold_triples & pred_triples)
        fp = len(pred_triples - gold_triples)
        fn = len(gold_triples - pred_triples)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {
            "frac": frac,
            "k_upgraded": k_up,
            "tp": tp, "fp": fp, "fn": fn,
            "f1": f1,
            "tuple_loss": (fp + fn) / max(1, n_all_triples),
            "total_cost": total_small_cost + extra_cost,
            "cost_ratio_vs_strong": (total_small_cost + extra_cost) / max(1e-9, total_strong_cost),
        }

    # Rank edges under 3 policies:
    # 1. uncertainty_only: sort by unc / extra_cost desc
    rank_unc = sorted(range(total_edges), key=lambda idx: items_est[idx][4] / max(1.0, items_est[idx][5]), reverse=True)
    # 2. fanout_estimated: sort by (w_hat * (unc + 0.02)) / extra_cost desc
    rank_est = sorted(range(total_edges), key=lambda idx: (items_est[idx][3] * (items_est[idx][4] + 0.02)) / max(1.0, items_est[idx][5]), reverse=True)
    # 3. fanout_oracle: sort by (w_star * (unc + 0.02)) / extra_cost desc
    rank_ora = sorted(range(total_edges), key=lambda idx: (items_ora[idx][3] * (items_ora[idx][4] + 0.02)) / max(1.0, items_ora[idx][5]), reverse=True)

    return {
        "task": task_name,
        "n_nodes_by_var": {k: len(v) for k, v in docs_by_var.items()},
        "n_all_triples": n_all_triples,
        "n_gold_triples": len(gold_triples),
        "total_edges": total_edges,
        "uncertainty_only": [eval_strategy(rank_unc, f) for f in budget_fracs],
        "fanout_estimated": [eval_strategy(rank_est, f) for f in budget_fracs],
        "fanout_oracle": [eval_strategy(rank_ora, f) for f in budget_fracs],
    }


async def run_all() -> None:
    OP_DIR.mkdir(parents=True, exist_ok=True)
    # Use 12-node subgraphs on D_cal / V so every edge has 144 pairs (compact & full thinking coverage within budget!)
    edge_specs = {
        "Q062": ("products_sf100", "products_sf100"),
        "Q063": ("products_sf100", "products_sf100"),
        "Q070": ("products_sf100", "products_sf100"),
        "Q072": ("products_sf100", "reviews_sf100_strat100"),
        "Q083": ("products_sf100", "products_sf100"),
        "Q066": ("products_sf100", "reviews_sf100_strat100"),
        "Q075": ("products_sf100", "products_sf100"),
        "Q079": ("products_sf100", "products_sf100"),
        "Q081": ("products_sf100", "products_sf100"),
        "Q082": ("products_sf100", "products_sf100"),
    }
    splits = load_splits()
    d_p_sub = set(sorted(splits["doc_ids"]["products_sf100"]["D_cal"])[:12])
    d_r_sub = set(sorted(splits["doc_ids"]["reviews_sf100_strat100"]["D_cal"])[:12])
    v_p_sub = set(sorted(splits["doc_ids"]["products_sf100"]["V"])[:12])
    v_r_sub = set(sorted(splits["doc_ids"]["reviews_sf100_strat100"]["V"])[:12])

    async with SGLangClient(concurrency=24) as client:
        d_edge_dfs, v_edge_dfs = {}, {}
        for qid in ["Q062", "Q063", "Q070", "Q072", "Q083"]:
            ls, rs = edge_specs[qid]
            b = await ensure_baseline(qid, "D_cal", client=client)
            rset = d_r_sub if "review" in rs else d_p_sub
            sub = b[b["left_doc_id"].isin(d_p_sub) & b["right_doc_id"].isin(rset)].reset_index(drop=True)
            d_edge_dfs[qid] = await ensure_strong_thinking(qid, "D_cal_sub12", True, sub, ls, rs, client, max_items=len(sub))
        for qid in ["Q066", "Q075", "Q079", "Q081", "Q082"]:
            ls, rs = edge_specs[qid]
            b = await ensure_baseline(qid, "V", client=client)
            rset = v_r_sub if "review" in rs else v_p_sub
            sub = b[b["left_doc_id"].isin(v_p_sub) & b["right_doc_id"].isin(rset)].reset_index(drop=True)
            v_edge_dfs[qid] = await ensure_strong_thinking(qid, "V_sub12", True, sub, ls, rs, client, max_items=len(sub))

    summary = {"dev": {}, "val": {}}
    for t in ["D-chain", "D-star", "D-mixed", "D-triangle"]:
        summary["dev"][t] = eval_multi_table_task(t, d_edge_dfs)
    for t in ["V-chain", "V-star", "V-mixed", "V-triangle"]:
        summary["val"][t] = eval_multi_table_task(t, v_edge_dfs)

    out_path = OP_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Op21 complete! Summary saved to {out_path}")
    for sec in ["dev", "val"]:
        print(f"\n=== {sec.upper()} MULTI-TABLE TASKS (at 30% strong budget) ===")
        for t, r in summary[sec].items():
            sm = r["uncertainty_only"][0]
            st = r["uncertainty_only"][-1]
            u30 = r["uncertainty_only"][2]
            e30 = r["fanout_estimated"][2]
            o30 = r["fanout_oracle"][2]
            print(
                f"  {t:10s} (gold_triples={r['n_gold_triples']:4d}): "
                f"small_F1={sm['f1']:.3f} strong_F1={st['f1']:.3f} | "
                f"@30%: unc_F1={u30['f1']:.3f} est_fanout_F1={e30['f1']:.3f} oracle_F1={o30['f1']:.3f} (cost_vs_strong={e30['cost_ratio_vs_strong']:.2f})"
            )


if __name__ == "__main__":
    asyncio.run(run_all())

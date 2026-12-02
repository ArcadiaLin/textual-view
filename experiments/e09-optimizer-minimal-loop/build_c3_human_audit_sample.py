"""Generate C3 disagreement-stratified human label verification sampling list (strictly D-only).

Outputs (under runs/e09-reconciliation/, untracked):
  - c3_human_audit_blind.csv: Blind annotation sheet (no E2/official/model labels shown)
  - c3_human_audit_key.json: Full strata, Horvitz-Thompson inclusion weights, and provenance
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/lzx/projs/textual-view")
SCRATCH_ROOT = Path("/home/lzx/.gemini/antigravity-cli/brain/14251544-d680-4808-9c7b-86bd3f34c4a2/scratch")
OUT_DIR = REPO_ROOT / "runs" / "e09-reconciliation"

sys.path.insert(0, str(REPO_ROOT / "experiments" / "e07-operator-zoo"))
sys.path.insert(0, str(SCRATCH_ROOT))

from zoo_common.g5_data import load_query_items, load_splits

SEED = 20261202
FILTER_QIDS = ["Q000", "Q010", "Q044"]
JOIN_QIDS = ["Q063", "Q064"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_official_filter_pos_asins(qid: str) -> set[str]:
    qnum = int(qid[1:])
    fp = REPO_ROOT / f"references/repos/SemCEB/results/raw/query_results/gpt-5.4-nano_sf1000_q{qnum}.parquet"
    df = pd.read_parquet(fp)
    return set(df["parent_asin"].astype(str))


def sample_indices(pool: list[int], k: int, rng: np.random.Generator) -> list[int]:
    if len(pool) <= k:
        return list(pool)
    return sorted(rng.choice(pool, size=k, replace=False).tolist())


def main() -> None:
    splits = load_splits()
    val_qs = set(splits["val_queries"])
    for q in FILTER_QIDS + JOIN_QIDS:
        if q in val_qs:
            raise RuntimeError(f"D-only guard blocked val_query {q}")

    # Load D-set candidate outputs from OP-19 (Qwen9B, Tacit9B) and g5_gemini_pool (CloudDM)
    q9_d = json.loads((SCRATCH_ROOT / "op19_explore/results_d/qwen9b_d.json").read_text())
    g2_d = json.loads((SCRATCH_ROOT / "op19_explore/results_d/gpu2_d.json").read_text())["tacit"]
    dm_all = json.loads((SCRATCH_ROOT / "zoo_common/g5_gemini_pool.json").read_text())

    # Check official aggregate selectivity on sf100/sf1000 for reference
    off_sf100 = json.loads(
        (REPO_ROOT / "references/repos/SemCEB/benchmark_queries/ground_truth_cache_gpt-5.4-nano_sf100.json").read_text()
    )
    off_sf1000 = json.loads(
        (REPO_ROOT / "references/repos/SemCEB/benchmark_queries/ground_truth_cache_gpt-5.4-nano_sf1000.json").read_text()
    )

    def lookup_official_sel(cond_text: str, is_join: bool) -> dict[str, Any] | None:
        cache = off_sf100 if is_join else off_sf1000
        for k, v in cache.items():
            if cond_text in k:
                return v
        return None

    rng = np.random.default_rng(SEED)
    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    per_query_summary: dict[str, Any] = {}

    sample_counter = 0

    # --- 1. Filter core D queries (D_cal, N=200 each) ---
    for qid in FILTER_QIDS:
        meta, items = load_query_items(qid, "D_cal", max_filter=200, allow_val=False)
        off_asins = load_official_filter_pos_asins(qid)
        k_slice = f"{qid}__D_cal"
        cond = meta["filter"]

        records = []
        for idx, it in enumerate(items):
            iid = it["item_id"]
            y_e2 = int(it["label"])
            y_off = 1 if str(it["cluster"]) in off_asins else 0
            p_q9 = float(q9_d[k_slice][iid]["prob"])
            p_tac = float(g2_d[k_slice][iid]["prob"])
            p_dm = float(dm_all[k_slice][iid]["prob"])
            yhat_q9, yhat_tac, yhat_dm = int(p_q9 >= 0.5), int(p_tac >= 0.5), int(p_dm >= 0.5)
            any_cand_diff = (yhat_q9 != y_e2) or (yhat_tac != y_e2) or (yhat_dm != y_e2)
            if y_e2 != y_off:
                stratum = "S1_e2_vs_official_diff"
            elif any_cand_diff:
                stratum = "S2_e2_eq_official_cand_diff"
            else:
                stratum = "S3_all_agree_pos" if y_e2 == 1 else "S3_all_agree_neg"
            records.append({
                "idx": idx, "item": it, "y_e2": y_e2, "y_off": y_off,
                "yhat_q9": yhat_q9, "yhat_tac": yhat_tac, "yhat_dm": yhat_dm,
                "stratum": stratum,
            })

        pools = {s: [r["idx"] for r in records if r["stratum"] == s]
                 for s in ["S1_e2_vs_official_diff", "S2_e2_eq_official_cand_diff", "S3_all_agree_pos", "S3_all_agree_neg"]}
        targets = {"S1_e2_vs_official_diff": 25, "S2_e2_eq_official_cand_diff": 20, "S3_all_agree_pos": 8, "S3_all_agree_neg": 7}

        chosen_by_stratum = {}
        for s, tgt in targets.items():
            chosen_idx = sample_indices(pools[s], tgt, rng)
            chosen_by_stratum[s] = {"pool_n": len(pools[s]), "sample_n": len(chosen_idx)}
            w = len(pools[s]) / len(chosen_idx) if chosen_idx else 0.0
            for ci in chosen_idx:
                r = records[ci]
                sample_counter += 1
                sid = f"AUD-{sample_counter:04d}"
                blind_rows.append({
                    "sample_id": sid,
                    "qid": qid,
                    "op": "filter",
                    "split": "D_cal",
                    "item_id": r["item"]["item_id"],
                    "predicate": cond,
                    "rendered_text": r["item"]["raw_text"],
                    "human_label": "",
                    "notes": "",
                })
                key_rows.append({
                    "sample_id": sid,
                    "qid": qid,
                    "op": "filter",
                    "split": "D_cal",
                    "item_id": r["item"]["item_id"],
                    "cluster": r["item"]["cluster"],
                    "stratum": s,
                    "ht_weight": round(w, 6),
                    "y_e2_27b_think": r["y_e2"],
                    "y_official_gpt54nano": r["y_off"],
                    "yhat_qwen9b": r["yhat_q9"],
                    "yhat_tacit9b": r["yhat_tac"],
                    "yhat_clouddm": r["yhat_dm"],
                })

        per_query_summary[qid] = {
            "op": "filter",
            "split": "D_cal",
            "pool_total": len(records),
            "e2_pos_rate": round(float(np.mean([r["y_e2"] for r in records])), 4),
            "official_pos_rate_on_slice": round(float(np.mean([r["y_off"] for r in records])), 4),
            "official_agg_sf1000": lookup_official_sel(cond, is_join=False),
            "e2_vs_official_disagree_rate": round(len(pools["S1_e2_vs_official_diff"]) / len(records), 4),
            "strata": chosen_by_stratum,
            "sampled_total": sum(v["sample_n"] for v in chosen_by_stratum.values()),
        }

    # --- 2. Join core D queries (D_cal, N=380 off-diagonal pairs each) ---
    for qid in JOIN_QIDS:
        meta, items = load_query_items(qid, "D_cal", max_left=20, max_right=20, allow_val=False)
        k_slice = f"{qid}__D_cal"
        cond = meta["filter"]

        records = []
        for idx, it in enumerate(items):
            iid = it["item_id"]
            y_e2 = int(it["label"])
            p_q9 = float(q9_d[k_slice][iid]["prob"])
            p_tac = float(g2_d[k_slice][iid]["prob"])
            p_dm = float(dm_all[k_slice][iid]["prob"])
            yhat_q9, yhat_tac, yhat_dm = int(p_q9 >= 0.5), int(p_tac >= 0.5), int(p_dm >= 0.5)
            if yhat_dm != y_e2:
                stratum = "J1_e2_vs_clouddm_diff"
            elif (yhat_q9 != y_e2) or (yhat_tac != y_e2):
                stratum = "J2_e2_eq_clouddm_local9b_diff"
            else:
                stratum = "J3_all_agree_pos" if y_e2 == 1 else "J3_all_agree_neg"
            records.append({
                "idx": idx, "item": it, "y_e2": y_e2,
                "yhat_q9": yhat_q9, "yhat_tac": yhat_tac, "yhat_dm": yhat_dm,
                "stratum": stratum,
            })

        pools = {s: [r["idx"] for r in records if r["stratum"] == s]
                 for s in ["J1_e2_vs_clouddm_diff", "J2_e2_eq_clouddm_local9b_diff", "J3_all_agree_pos", "J3_all_agree_neg"]}
        targets = {"J1_e2_vs_clouddm_diff": 20, "J2_e2_eq_clouddm_local9b_diff": 25, "J3_all_agree_pos": 8, "J3_all_agree_neg": 7}

        chosen_by_stratum = {}
        for s, tgt in targets.items():
            chosen_idx = sample_indices(pools[s], tgt, rng)
            chosen_by_stratum[s] = {"pool_n": len(pools[s]), "sample_n": len(chosen_idx)}
            w = len(pools[s]) / len(chosen_idx) if chosen_idx else 0.0
            for ci in chosen_idx:
                r = records[ci]
                sample_counter += 1
                sid = f"AUD-{sample_counter:04d}"
                blind_rows.append({
                    "sample_id": sid,
                    "qid": qid,
                    "op": "join",
                    "split": "D_cal",
                    "item_id": r["item"]["item_id"],
                    "predicate": cond,
                    "rendered_text": r["item"]["raw_text"],
                    "human_label": "",
                    "notes": "",
                })
                key_rows.append({
                    "sample_id": sid,
                    "qid": qid,
                    "op": "join",
                    "split": "D_cal",
                    "item_id": r["item"]["item_id"],
                    "cluster": r["item"]["cluster"],
                    "stratum": s,
                    "ht_weight": round(w, 6),
                    "y_e2_27b_think": r["y_e2"],
                    "y_official_gpt54nano": None,
                    "yhat_qwen9b": r["yhat_q9"],
                    "yhat_tacit9b": r["yhat_tac"],
                    "yhat_clouddm": r["yhat_dm"],
                })

        per_query_summary[qid] = {
            "op": "join",
            "split": "D_cal",
            "pool_total": len(records),
            "e2_pos_rate": round(float(np.mean([r["y_e2"] for r in records])), 4),
            "official_per_item_available": False,
            "official_agg_sf100": lookup_official_sel(cond, is_join=True),
            "strata": chosen_by_stratum,
            "sampled_total": sum(v["sample_n"] for v in chosen_by_stratum.values()),
        }

    # Deterministically shuffle blind_rows so annotator does not see stratum ordering
    order = rng.permutation(len(blind_rows))
    blind_shuffled = [blind_rows[i] for i in order]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blind_csv = OUT_DIR / "c3_human_audit_blind.csv"
    with open(blind_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["sample_id", "qid", "op", "split", "item_id", "predicate", "rendered_text", "human_label", "notes"],
        )
        w.writeheader()
        w.writerows(blind_shuffled)

    key_json = OUT_DIR / "c3_human_audit_key.json"
    summary_obj = {
        "seed": SEED,
        "d_only": True,
        "total_sampled": len(key_rows),
        "blind_csv": str(blind_csv),
        "blind_csv_sha256": sha256_file(blind_csv),
        "per_query_summary": per_query_summary,
        "items": key_rows,
    }
    key_json.write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False))
    print(f"C3 complete: total_sampled={len(key_rows)} -> {blind_csv}")
    print(f"blind_csv sha256 = {summary_obj['blind_csv_sha256']}")
    print(f"key_json  sha256 = {sha256_file(key_json)}")
    print(json.dumps(per_query_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

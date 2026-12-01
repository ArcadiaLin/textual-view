"""Unified entity-level data split generator and loader (frozen across all 22 operators)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
E2_DATA_DIR = REPO_ROOT / "experiments" / "e02-semceb-oracle" / "data" / "slices"
RUNS_DIR = REPO_ROOT / "runs" / "operator-zoo"
SPLITS_PATH = RUNS_DIR / "frozen_splits.json"

SPLIT_SEED = 20261130

# Query roles frozen in docs/discussions/2026-11-30-physical-operator-zoo.md
DEV_QUERIES = [
    "Q000", "Q002", "Q007", "Q010", "Q014", "Q015", "Q022", "Q023", "Q028",
    "Q037", "Q039", "Q040", "Q044", "Q046", "Q047", "Q062", "Q063", "Q064",
    "Q067", "Q068", "Q070", "Q071", "Q072", "Q083", "Q086", "Q089", "Q093",
]

VAL_QUERIES = [
    "Q006", "Q020", "Q024", "Q030", "Q031", "Q032", "Q034", "Q036", "Q041",
    "Q045", "Q065", "Q066", "Q069", "Q075", "Q079", "Q080", "Q081", "Q082",
    "Q088", "Q091", "Q098",
]

DERIVED_TASKS = {
    "D-chain": {"edges": [("Q063", "A", "B"), ("Q062", "B", "C")], "role": "D"},
    "V-chain": {"edges": [("Q079", "A", "B"), ("Q082", "B", "C")], "role": "V"},
    "D-star": {"edges": [("Q063", "A", "B"), ("Q083", "A", "C")], "role": "D"},
    "V-star": {"edges": [("Q079", "A", "B"), ("Q081", "A", "C")], "role": "V"},
    "D-mixed": {"edges": [("Q063", "A", "B"), ("Q072", "B", "R")], "role": "D"},
    "V-mixed": {"edges": [("Q079", "A", "B"), ("Q066", "B", "R")], "role": "V"},
    "D-triangle": {
        "edges": [("Q062", "A", "B"), ("Q083", "B", "C"), ("Q070", "A", "C")],
        "role": "D",
    },
    "V-triangle": {
        "edges": [("Q079", "A", "B"), ("Q082", "B", "C"), ("Q075", "A", "C")],
        "role": "V",
    },
    "D-conj": {"edges": [("Q062", "A", "B"), ("Q083", "A", "B")], "role": "D"},
    "V-conj": {"edges": [("Q079", "A", "B"), ("Q082", "A", "B")], "role": "V"},
}


def build_and_freeze_splits(force: bool = False) -> dict[str, Any]:
    if SPLITS_PATH.exists() and not force:
        return json.loads(SPLITS_PATH.read_text())

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SPLIT_SEED)

    p1000 = pd.read_parquet(E2_DATA_DIR / "products_sf1000.parquet")
    p100 = pd.read_parquet(E2_DATA_DIR / "products_sf100.parquet")
    r1000 = pd.read_parquet(E2_DATA_DIR / "reviews_sf1000.parquet")
    r100s = pd.read_parquet(E2_DATA_DIR / "reviews_sf100_strat100.parquet")
    r10 = pd.read_parquet(E2_DATA_DIR / "reviews_sf10.parquet")

    # 1. Core products_sf100: 100 unique parent_asin -> 60 D (40 D-train, 20 D-cal) + 40 V
    p100_asins = sorted(p100["parent_asin"].unique().tolist())
    perm100 = rng.permutation(len(p100_asins))
    p100_shuffled = [p100_asins[i] for i in perm100]
    d_train_100_asins = sorted(p100_shuffled[:40])
    d_cal_100_asins = sorted(p100_shuffled[40:60])
    d_100_asins = sorted(d_train_100_asins + d_cal_100_asins)
    v_100_asins = sorted(p100_shuffled[60:])

    # 2. Remaining 900 products in products_sf1000 -> 540 D (360 D-train, 180 D-cal) + 360 V
    p100_set = set(p100_asins)
    rest_asins = sorted([a for a in p1000["parent_asin"].unique().tolist() if a not in p100_set])
    perm900 = rng.permutation(len(rest_asins))
    rest_shuffled = [rest_asins[i] for i in perm900]
    d_train_1000_asins = sorted(d_train_100_asins + rest_shuffled[:360])
    d_cal_1000_asins = sorted(d_cal_100_asins + rest_shuffled[360:540])
    d_1000_asins = sorted(d_train_1000_asins + d_cal_1000_asins)
    v_1000_asins = sorted(v_100_asins + rest_shuffled[540:])

    # Verify strict zero overlap
    assert not (set(d_100_asins) & set(v_100_asins))
    assert not (set(d_1000_asins) & set(v_1000_asins))
    assert set(d_train_1000_asins).isdisjoint(set(d_cal_1000_asins))

    # Map to doc_ids for each slice
    def filter_doc_ids(df: pd.DataFrame, asin_set: set[str]) -> list[str]:
        return df[df["parent_asin"].isin(asin_set)]["doc_id"].tolist()

    # For reviews_sf1000, also build fixed stratified subsamples (up to 2000 rows per split)
    def subsample_reviews(df: pd.DataFrame, asin_set: set[str], cap: int, seed_offset: int) -> list[str]:
        sub = df[df["parent_asin"].isin(asin_set)]
        if len(sub) <= cap:
            return sub["doc_id"].tolist()
        local_rng = np.random.default_rng(SPLIT_SEED + seed_offset)
        idx = local_rng.choice(len(sub), size=cap, replace=False)
        idx.sort()
        return sub.iloc[idx]["doc_id"].tolist()

    # For reviews_sf10 (7 unique parent_asin), split 4 D / 3 V by parent_asin
    r10_asins = sorted(r10["parent_asin"].unique().tolist())
    # Keep consistent with p100 split if possible, else balanced 4/3
    r10_d_asins = [a for a in r10_asins if a in set(d_100_asins)]
    r10_v_asins = [a for a in r10_asins if a in set(v_100_asins)]

    payload: dict[str, Any] = {
        "seed": SPLIT_SEED,
        "dev_queries": DEV_QUERIES,
        "val_queries": VAL_QUERIES,
        "derived_tasks": DERIVED_TASKS,
        "asins": {
            "products_sf100": {
                "D_train": d_train_100_asins,
                "D_cal": d_cal_100_asins,
                "D": d_100_asins,
                "V": v_100_asins,
            },
            "products_sf1000": {
                "D_train": d_train_1000_asins,
                "D_cal": d_cal_1000_asins,
                "D": d_1000_asins,
                "V": v_1000_asins,
            },
            "reviews_sf10": {
                "D": r10_d_asins,
                "V": r10_v_asins,
            },
        },
        "doc_ids": {
            "products_sf100": {
                "D_train": filter_doc_ids(p100, set(d_train_100_asins)),
                "D_cal": filter_doc_ids(p100, set(d_cal_100_asins)),
                "D": filter_doc_ids(p100, set(d_100_asins)),
                "V": filter_doc_ids(p100, set(v_100_asins)),
            },
            "reviews_sf100_strat100": {
                "D_train": filter_doc_ids(r100s, set(d_train_100_asins)),
                "D_cal": filter_doc_ids(r100s, set(d_cal_100_asins)),
                "D": filter_doc_ids(r100s, set(d_100_asins)),
                "V": filter_doc_ids(r100s, set(v_100_asins)),
            },
            "products_sf1000": {
                "D_train": filter_doc_ids(p1000, set(d_train_1000_asins)),
                "D_cal": filter_doc_ids(p1000, set(d_cal_1000_asins)),
                "D": filter_doc_ids(p1000, set(d_1000_asins)),
                "V": filter_doc_ids(p1000, set(v_1000_asins)),
            },
            "reviews_sf1000_full": {
                "D_train": filter_doc_ids(r1000, set(d_train_1000_asins)),
                "D_cal": filter_doc_ids(r1000, set(d_cal_1000_asins)),
                "D": filter_doc_ids(r1000, set(d_1000_asins)),
                "V": filter_doc_ids(r1000, set(v_1000_asins)),
            },
            "reviews_sf1000_cap2000": {
                "D_train": subsample_reviews(r1000, set(d_train_1000_asins), 1300, 11),
                "D_cal": subsample_reviews(r1000, set(d_cal_1000_asins), 700, 12),
                "V": subsample_reviews(r1000, set(v_1000_asins), 2000, 13),
            },
            "reviews_sf10": {
                "D": filter_doc_ids(r10, set(r10_d_asins)),
                "V": filter_doc_ids(r10, set(r10_v_asins)),
            },
        },
    }
    payload["doc_ids"]["reviews_sf1000_cap2000"]["D"] = (
        payload["doc_ids"]["reviews_sf1000_cap2000"]["D_train"]
        + payload["doc_ids"]["reviews_sf1000_cap2000"]["D_cal"]
    )

    canonical = json.dumps(payload, sort_keys=True)
    payload["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()

    SPLITS_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def load_splits() -> dict[str, Any]:
    if not SPLITS_PATH.exists():
        return build_and_freeze_splits()
    return json.loads(SPLITS_PATH.read_text())


if __name__ == "__main__":
    s = build_and_freeze_splits()
    print(f"Frozen splits written to {SPLITS_PATH} (sha256={s['sha256'][:16]}...)")
    for slice_name, groups in s["doc_ids"].items():
        summary = {k: len(v) for k, v in groups.items()}
        print(f"  {slice_name}: {summary}")

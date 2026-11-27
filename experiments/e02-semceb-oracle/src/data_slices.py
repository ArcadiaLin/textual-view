"""Deterministic SemCEB data slice extraction and 89-query pure-text filtering."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")

SLICE_SPECS = {
    "filter_products": {
        "op": "filter",
        "left_table": "products_sf1000",
        "right_table": None,
        "phase": 1,
    },
    "filter_reviews": {
        "op": "filter",
        "left_table": "reviews_sf1000",
        "right_table": None,
        "phase": 1,
    },
    "join_products_products": {
        "op": "join",
        "left_table": "products_sf100",
        "right_table": "products_sf100",
        "phase": 2,
    },
    "join_reviews_reviews": {
        "op": "join",
        "left_table": "reviews_sf10",
        "right_table": "reviews_sf10",
        "phase": 2,
    },
    "join_products_reviews": {
        "op": "join",
        "left_table": "products_sf100",
        "right_table": "reviews_sf100_strat100",
        "phase": 2,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_products_sf(products_parquet: Path, scale_factor: int, seed: int = 42) -> pd.DataFrame:
    with duckdb.connect() as con:
        row_nums = con.execute(
            "SELECT file_row_number FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number",
            [str(products_parquet)],
        ).df()
    selected = (
        row_nums.sample(frac=1.0, replace=False, random_state=seed)
        .reset_index(drop=True)
        .head(scale_factor)
        .reset_index(drop=True)
    )
    selected["sample_order"] = range(len(selected))
    with duckdb.connect() as con:
        con.register("selected_rows", selected)
        df = (
            con.execute(
                """
                SELECT
                    p.parent_asin,
                    p.product_title,
                    p.subtitle,
                    p.author,
                    p.features_json,
                    p.description_json,
                    p.details_json
                FROM read_parquet(?, file_row_number=true) AS p
                JOIN selected_rows AS s ON p.file_row_number = s.file_row_number
                ORDER BY s.sample_order
                """,
                [str(products_parquet)],
            )
            .df()
            .reset_index(drop=True)
        )
    df.insert(0, "doc_id", [f"prod_{i:04d}_{a}" for i, a in enumerate(df["parent_asin"])])
    return df


def load_reviews_for_products(reviews_parquet: Path, products_df: pd.DataFrame) -> pd.DataFrame:
    asins = pd.DataFrame({"asin": products_df["parent_asin"].dropna().unique()})
    with duckdb.connect() as con:
        con.register("selected_asins", asins)
        df = (
            con.execute(
                """
                SELECT
                    r.file_row_number,
                    r.asin,
                    r.parent_asin,
                    r.user_id,
                    r.timestamp_ms,
                    r.rating,
                    r.verified_purchase,
                    r.helpful_vote,
                    r.review_title,
                    r.review_text
                FROM read_parquet(?, file_row_number=true) AS r
                WHERE r.asin IN (SELECT asin FROM selected_asins)
                ORDER BY r.file_row_number
                """,
                [str(reviews_parquet)],
            )
            .df()
            .reset_index(drop=True)
        )
    df.insert(
        0,
        "doc_id",
        [f"rev_{int(rn):07d}_{a}" for rn, a in zip(df["file_row_number"], df["asin"])],
    )
    return df


def stratified_sample_reviews_by_asin(
    reviews_df: pd.DataFrame, target_n: int = 100, seed: int = 42
) -> pd.DataFrame:
    counts = reviews_df.groupby("asin", sort=True).size()
    n_groups = len(counts)
    if target_n < n_groups:
        raise ValueError(f"target_n={target_n} < n_groups={n_groups}")

    rem_budget = target_n - n_groups
    weights = counts / counts.sum()
    raw_extra = weights * rem_budget
    extra = np.floor(raw_extra).astype(int)
    leftover = rem_budget - int(extra.sum())
    if leftover > 0:
        frac = (raw_extra - extra).sort_values(ascending=False, kind="mergesort")
        for asin in frac.index[:leftover]:
            extra[asin] += 1
    alloc = (1 + extra).clip(upper=counts)
    if int(alloc.sum()) != target_n:
        raise RuntimeError(f"Allocation sum mismatch: {int(alloc.sum())} != {target_n}")

    rng = np.random.default_rng(seed)
    picked = []
    for asin, k in alloc.items():
        grp = reviews_df[reviews_df["asin"] == asin]
        idx = rng.choice(grp.index.to_numpy(), size=int(k), replace=False)
        picked.append(reviews_df.loc[sorted(idx)])
    return pd.concat(picked, ignore_index=False).sort_values("file_row_number").reset_index(drop=True)


def build_all_slices(semceb_data_dir: Path, seed: int = 42) -> dict[str, pd.DataFrame]:
    products_parquet = semceb_data_dir / "products_filtered_with_embeddings.parquet"
    reviews_parquet = semceb_data_dir / "reviews_filtered_with_embeddings.parquet"

    products_sf1000 = load_products_sf(products_parquet, scale_factor=1000, seed=seed)
    reviews_sf1000 = load_reviews_for_products(reviews_parquet, products_sf1000)

    products_sf100 = products_sf1000.head(100).reset_index(drop=True)
    reviews_sf100 = load_reviews_for_products(reviews_parquet, products_sf100)
    reviews_sf10 = load_reviews_for_products(reviews_parquet, products_sf100.head(10))
    reviews_sf100_strat100 = stratified_sample_reviews_by_asin(reviews_sf100, target_n=100, seed=seed)

    assert len(products_sf1000) == 1000
    assert len(reviews_sf1000) == 10335
    assert len(products_sf100) == 100
    assert len(reviews_sf100) == 961
    assert len(reviews_sf10) == 173
    assert len(reviews_sf100_strat100) == 100
    assert reviews_sf100_strat100["asin"].nunique() == reviews_sf100["asin"].nunique() == 68

    return {
        "products_sf1000": products_sf1000,
        "reviews_sf1000": reviews_sf1000,
        "products_sf100": products_sf100,
        "reviews_sf10": reviews_sf10,
        "reviews_sf100_strat100": reviews_sf100_strat100,
    }


def _short_table(dataset_entry: str) -> str:
    raw = re.split(r"\s+as\s+", dataset_entry, flags=re.IGNORECASE)[0].strip()
    if "products" in raw:
        return "products"
    if "reviews" in raw:
        return "reviews"
    raise ValueError(f"Unknown dataset table in {dataset_entry!r}")


def load_pure_text_queries(queries_jsonl: Path) -> list[dict]:
    out: list[dict] = []
    for line in queries_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        refs = PLACEHOLDER_RE.findall(q["filter"])
        has_img = any("image" in r.lower() or "img" in r.lower() for r in refs) or (
            "image" in str(q.get("modality", "")).lower()
        )
        if has_img:
            continue

        ds = q["datasets"]
        if len(ds) == 1:
            t = _short_table(ds[0])
            slice_name = f"filter_{t}"
        elif len(ds) == 2:
            t0, t1 = _short_table(ds[0]), _short_table(ds[1])
            slice_name = f"join_{t0}_{t1}"
        else:
            raise ValueError(f"Unsupported datasets count for query {q['id']}: {ds}")

        spec = SLICE_SPECS[slice_name]
        enriched = dict(q)
        enriched["slice"] = slice_name
        enriched["op"] = spec["op"]
        enriched["phase"] = spec["phase"]
        enriched["left_table"] = spec["left_table"]
        enriched["right_table"] = spec["right_table"]
        out.append(enriched)

    out.sort(key=lambda x: (x["phase"], x["slice"], int(x["id"])))
    assert len(out) == 89, f"Expected 89 pure-text queries, got {len(out)}"
    return out

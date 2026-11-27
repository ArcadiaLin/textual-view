#!/usr/bin/env python3
"""Step 3: Strictly validate raw JSONL outputs and compile E2 + SemCEB-compatible datasets."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from src.data_slices import sha256_file  # noqa: E402
from src.prompts import (  # noqa: E402
    PLACEHOLDER_RE,
    PROMPT_VERSION,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    parse_dataset_aliases,
)
from src.provenance import (  # noqa: E402
    freeze_or_verify_run_manifest,
    read_jsonl_records,
    verify_data_manifest,
)

PRODUCT_ID_COLS = ("parent_asin",)
REVIEW_ID_COLS = ("asin", "user_id", "parent_asin", "timestamp_ms")

SLICE_SF_TAG = {
    "filter_products": ("1000", 1000),
    "filter_reviews": ("1000", 1000),
    "join_products_products": ("100", 100),
    "join_reviews_reviews": ("10", 10),
    "join_products_reviews": ("100_strat100", "100_strat100"),
}


def safe_cache_name(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_").replace(" ", "_")


def make_semceb_cache_key(q: dict, model_name: str, scale_factor: int | str) -> str:
    """Replicate SemCEB lotus_backend._make_cache_key format."""
    aliases = parse_dataset_aliases(q["datasets"])
    datasets_str = ", ".join(f"{alias}:{table}" for alias, table in aliases)
    if q["op"] == "filter":
        query_str = PLACEHOLDER_RE.sub(lambda m: f"{{{m.group(1).split('.')[-1]}}}", q["filter"])
        sys_prompt = SYSTEM_PROMPT_FILTER
    else:
        query_str = q["filter"]
        sys_prompt = SYSTEM_PROMPT_JOIN
    key_data = {
        "model_name": model_name,
        "system_prompt": sys_prompt,
        "query_type": q["op"],
        "datasets": datasets_str,
        "scale_factor": scale_factor,
        "query": query_str,
    }
    return " | ".join(f"{k}='{v}'" for k, v in key_data.items())


def build_semceb_positive_df(
    q: dict,
    positive_keys: list[tuple[str, str]],
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build compact positive-only DataFrame matching SemCEB lotus_backend ID columns."""
    left_df = tables[q["left_table"]].set_index("doc_id")
    l_id_cols = PRODUCT_ID_COLS if "products" in q["left_table"] else REVIEW_ID_COLS

    if q["op"] == "filter":
        if not positive_keys:
            return pd.DataFrame({c: pd.Series(dtype=left_df[c].dtype) for c in l_id_cols})
        l_ids = [k[0] for k in positive_keys]
        return left_df.loc[l_ids, list(l_id_cols)].reset_index(drop=True)

    (l_alias, _), (r_alias, _) = parse_dataset_aliases(q["datasets"])
    right_df = tables[q["right_table"]].set_index("doc_id")
    r_id_cols = PRODUCT_ID_COLS if "products" in q["right_table"] else REVIEW_ID_COLS

    if not positive_keys:
        cols = {f"{l_alias}.{c}": pd.Series(dtype=left_df[c].dtype) for c in l_id_cols}
        cols.update({f"{r_alias}.{c}": pd.Series(dtype=right_df[c].dtype) for c in r_id_cols})
        return pd.DataFrame(cols)

    l_ids = [k[0] for k in positive_keys]
    r_ids = [k[1] for k in positive_keys]
    l_part = left_df.loc[l_ids, list(l_id_cols)].reset_index(drop=True)
    l_part.columns = [f"{l_alias}.{c}" for c in l_id_cols]
    r_part = right_df.loc[r_ids, list(r_id_cols)].reset_index(drop=True)
    r_part.columns = [f"{r_alias}.{c}" for c in r_id_cols]
    return pd.concat([l_part, r_part], axis=1)


def validate_query_records(
    q: dict,
    raw_path: Path,
    expected_keys: set[tuple[str, str]],
    expected_fingerprint: str,
    expected_model: str,
    expected_prompt_version: str,
) -> dict:
    """Validate all JSONL records for one query against exact expected key set and provenance."""
    valid_records, corrupted_lines = read_jsonl_records(raw_path)
    dedup: dict[tuple[str, str], dict] = {}
    invalid_records: list[dict] = []
    error_records = 0

    qid = int(q["id"])
    for rec in valid_records:
        key = (str(rec.get("left_doc_id", "")), str(rec.get("right_doc_id", "")))
        reasons: list[str] = []
        if int(rec.get("query_id", -1)) != qid:
            reasons.append(f"query_id={rec.get('query_id')}!={qid}")
        if rec.get("slice") != q["slice"]:
            reasons.append(f"slice={rec.get('slice')}!={q['slice']}")
        if rec.get("run_fingerprint") != expected_fingerprint:
            reasons.append("run_fingerprint_mismatch")
        if rec.get("model") != expected_model:
            reasons.append(f"model={rec.get('model')}!={expected_model}")
        if rec.get("prompt_version") != expected_prompt_version:
            reasons.append(f"prompt_version={rec.get('prompt_version')}!={expected_prompt_version}")
        if key not in expected_keys:
            reasons.append(f"unknown_key={key}")

        if reasons:
            invalid_records.append({"key": key, "reasons": reasons})
            continue

        if rec.get("verdict") in (0, 1):
            dedup[key] = rec
        else:
            error_records += 1

    missing_keys = expected_keys - set(dedup.keys())
    is_complete = (len(missing_keys) == 0) and (len(invalid_records) == 0)

    return {
        "dedup": dedup,
        "expected": len(expected_keys),
        "labeled": len(dedup),
        "missing": len(missing_keys),
        "invalid_count": len(invalid_records),
        "invalid_samples": invalid_records[:5],
        "corrupted_lines": len(corrupted_lines),
        "error_records": error_records,
        "complete": is_complete,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate and build E2 + SemCEB-compatible datasets.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Export partial dataset without failing on incomplete queries (invalid records still fail unless clean).",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    llm_cfg = cfg["llm"]
    model_name = str(llm_cfg["model"])
    prompt_version = str(cfg.get("prompt_version", PROMPT_VERSION))

    data_manifest = verify_data_manifest(EXP_DIR, cfg)
    slices_dir = (EXP_DIR / paths["slices_dir"]).resolve()
    queries_path = (EXP_DIR / paths["queries_frozen_jsonl"]).resolve()
    raw_dir = (EXP_DIR / paths["raw_outputs_dir"]).resolve()
    out_dir = (EXP_DIR / paths["final_dataset_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_fingerprint, _ = freeze_or_verify_run_manifest(raw_dir, cfg, data_manifest, allow_create=False)

    queries = [json.loads(l) for l in queries_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tables = {p.stem: pd.read_parquet(p) for p in slices_dir.glob("*.parquet")}

    compat_dir = out_dir / "semceb_compat"
    compat_qr_dir = compat_dir / "query_results"
    compat_qr_dir.mkdir(parents=True, exist_ok=True)
    safe_model = safe_cache_name(model_name)
    compat_caches: dict[str, dict] = {}

    filter_rows: list[dict] = []
    join_rows: list[dict] = []
    summary_rows: list[dict] = []
    incomplete_queries: list[dict] = []
    total_invalid = 0
    total_corrupted = 0

    for q in queries:
        qid = int(q["id"])
        l_ids = [str(x) for x in tables[q["left_table"]]["doc_id"].tolist()]
        if q["op"] == "filter":
            expected_keys = {(lid, "") for lid in l_ids}
        else:
            r_ids = [str(x) for x in tables[q["right_table"]]["doc_id"].tolist()]
            expected_keys = {(lid, rid) for lid in l_ids for rid in r_ids}

        raw_path = raw_dir / f"Q{qid:03d}.jsonl"
        val = validate_query_records(
            q,
            raw_path,
            expected_keys=expected_keys,
            expected_fingerprint=run_fingerprint,
            expected_model=model_name,
            expected_prompt_version=prompt_version,
        )
        dedup = val["dedup"]
        total_invalid += val["invalid_count"]
        total_corrupted += val["corrupted_lines"]

        if not val["complete"]:
            incomplete_queries.append(
                {
                    "query_id": qid,
                    "slice": q["slice"],
                    "labeled": val["labeled"],
                    "expected": val["expected"],
                    "missing": val["missing"],
                    "invalid": val["invalid_count"],
                    "corrupted_lines": val["corrupted_lines"],
                    "invalid_samples": val["invalid_samples"],
                }
            )

        got = val["labeled"]
        pos_keys = sorted(k for k, r in dedup.items() if int(r["verdict"]) == 1)
        pos = len(pos_keys)
        repaired = sum(1 for r in dedup.values() if r.get("repaired"))
        tot_pt = sum(int(r.get("prompt_tokens", 0)) for r in dedup.values())
        tot_cached = sum(int(r.get("cached_tokens", 0)) for r in dedup.values())
        tot_ct = sum(int(r.get("completion_tokens", 0)) for r in dedup.values())

        summary_rows.append(
            {
                "query_id": qid,
                "slice": q["slice"],
                "op": q["op"],
                "expected": val["expected"],
                "labeled": got,
                "missing": val["missing"],
                "invalid": val["invalid_count"],
                "corrupted_lines": val["corrupted_lines"],
                "positives": pos,
                "selectivity": round(pos / got, 6) if got else None,
                "repaired": repaired,
                "errors": val["error_records"],
                "avg_prompt_tokens": round(tot_pt / got, 1) if got else None,
                "avg_completion_tokens": round(tot_ct / got, 1) if got else None,
                "cache_hit_pct": round(100.0 * tot_cached / tot_pt, 1) if tot_pt else None,
                "complete": val["complete"],
            }
        )

        # Export SemCEB-compatible positive Parquet & cache entry for complete queries (or partial when allowed)
        if val["complete"] or (args.allow_incomplete and got > 0):
            sf_str, sf_val = SLICE_SF_TAG[q["slice"]]
            pos_df = build_semceb_positive_df(q, pos_keys, tables)
            qr_path = compat_qr_dir / f"{safe_model}_sf{sf_str}_q{qid}.parquet"
            tmp_qr = qr_path.with_suffix(".parquet.tmp")
            pos_df.to_parquet(tmp_qr, index=False)
            tmp_qr.replace(qr_path)

            if val["complete"]:
                cache_bucket = compat_caches.setdefault(sf_str, {})
                ckey = make_semceb_cache_key(q, model_name, sf_val)
                cache_bucket[ckey] = {
                    "cardinality": pos,
                    "selectivity": pos / val["expected"],
                }

        for rec in dedup.values():
            compact = {
                "query_id": int(rec["query_id"]),
                "slice": str(rec["slice"]),
                "left_doc_id": str(rec["left_doc_id"]),
                "right_doc_id": str(rec.get("right_doc_id", "")),
                "verdict": int(rec["verdict"]),
                "initial_verdict": rec.get("initial_verdict"),
                "repaired": bool(rec.get("repaired", False)),
                "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                "cached_tokens": int(rec.get("cached_tokens", 0)),
                "completion_tokens": int(rec.get("completion_tokens", 0)),
                "elapsed_s": float(rec.get("elapsed_s", 0.0)),
                "model": str(rec.get("model", "")),
                "prompt_version": str(rec.get("prompt_version", "")),
                "run_fingerprint": str(rec.get("run_fingerprint", "")),
            }
            if q["op"] == "filter":
                filter_rows.append(compact)
            else:
                join_rows.append(compact)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "query_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    if total_invalid > 0:
        print(f"ERROR: Found {total_invalid} invalid records (mismatched query_id/slice/fingerprint or unknown keys)!")
        for item in [x for x in incomplete_queries if x["invalid"] > 0][:10]:
            print(" ", item)
        sys.exit(1)

    if incomplete_queries and not args.allow_incomplete:
        print(f"ERROR: {len(incomplete_queries)} queries are incomplete (use --allow-incomplete to export partial):")
        for item in incomplete_queries[:15]:
            print(" ", item)
        sys.exit(1)

    # Atomically write SemCEB-compatible ground_truth_cache_*.json files
    compat_cache_files: dict[str, str] = {}
    for sf_str, cache_dict in sorted(compat_caches.items()):
        cpath = compat_dir / f"ground_truth_cache_{safe_model}_sf{sf_str}.json"
        ctmp = cpath.with_suffix(".json.tmp")
        ctmp.write_text(json.dumps(cache_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        ctmp.replace(cpath)
        compat_cache_files[f"sf{sf_str}"] = str(cpath.relative_to(EXP_DIR))

    artifacts: dict[str, dict] = {}
    if filter_rows:
        fdf = (
            pd.DataFrame(filter_rows)
            .drop(columns=["right_doc_id"])
            .sort_values(["query_id", "left_doc_id"])
            .reset_index(drop=True)
        )
        fp = out_dir / "filter_labels.parquet"
        ftmp = fp.with_suffix(".parquet.tmp")
        fdf.to_parquet(ftmp, index=False)
        ftmp.replace(fp)
        artifacts["filter_labels"] = {"path": str(fp.relative_to(EXP_DIR)), "rows": len(fdf), "sha256": sha256_file(fp)}
    if join_rows:
        jdf = (
            pd.DataFrame(join_rows)
            .sort_values(["query_id", "left_doc_id", "right_doc_id"])
            .reset_index(drop=True)
        )
        jp = out_dir / "join_labels.parquet"
        jtmp = jp.with_suffix(".parquet.tmp")
        jdf.to_parquet(jtmp, index=False)
        jtmp.replace(jp)
        artifacts["join_labels"] = {"path": str(jp.relative_to(EXP_DIR)), "rows": len(jdf), "sha256": sha256_file(jp)}

    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": run_fingerprint,
        "complete": (len(incomplete_queries) == 0 and total_invalid == 0),
        "incomplete_count": len(incomplete_queries),
        "invalid_records_total": total_invalid,
        "corrupted_lines_skipped": total_corrupted,
        "artifacts": artifacts,
        "semceb_compat": {
            "query_results_dir": str(compat_qr_dir.relative_to(EXP_DIR)),
            "cache_files": compat_cache_files,
        },
        "summary_csv": str(summary_csv.relative_to(EXP_DIR)),
    }
    mpath = out_dir / "dataset_manifest.json"
    mtmp = mpath.with_suffix(".json.tmp")
    mtmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    mtmp.replace(mpath)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

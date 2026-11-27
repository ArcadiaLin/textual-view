#!/usr/bin/env python3
"""Step 1: Deterministically materialize frozen E2 data slices, 89 pure-text queries, and manifest."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from src.data_slices import build_all_slices, load_pure_text_queries, sha256_file  # noqa: E402


def get_git_commit(cwd: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare frozen E2 slices and manifest.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    paths = cfg["paths"]

    semceb_data_dir = (EXP_DIR / paths["semceb_data_dir"]).resolve()
    semceb_queries_jsonl = (EXP_DIR / paths["semceb_queries_jsonl"]).resolve()
    slices_dir = (EXP_DIR / paths["slices_dir"]).resolve()
    queries_frozen_jsonl = (EXP_DIR / paths["queries_frozen_jsonl"]).resolve()
    manifest_json = (EXP_DIR / paths["manifest_json"]).resolve()

    slices_dir.mkdir(parents=True, exist_ok=True)
    queries_frozen_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Extracting slices from {semceb_data_dir} (seed={seed})...")
    slices = build_all_slices(semceb_data_dir, seed=seed)

    slice_manifest: dict[str, dict] = {}
    for name, df in slices.items():
        out_path = slices_dir / f"{name}.parquet"
        df.to_parquet(out_path, index=False)
        slice_manifest[name] = {
            "path": str(out_path.relative_to(EXP_DIR)),
            "rows": int(len(df)),
            "columns": list(df.columns),
            "sha256": sha256_file(out_path),
        }
        print(f"  - {name}: {len(df):,} rows -> {out_path.relative_to(EXP_DIR)}")

    print(f"[2/3] Filtering 89 pure-text queries from {semceb_queries_jsonl}...")
    queries = load_pure_text_queries(semceb_queries_jsonl)
    with queries_frozen_jsonl.open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Compute exact expected pair counts per slice
    slice_counts: dict[str, dict[str, int]] = {}
    total_pairs = 0
    for q in queries:
        sname = q["slice"]
        l_n = len(slices[q["left_table"]])
        r_n = len(slices[q["right_table"]]) if q["right_table"] else 1
        n_pairs = l_n * r_n
        total_pairs += n_pairs
        entry = slice_counts.setdefault(sname, {"queries": 0, "pairs_per_query": n_pairs, "total_pairs": 0})
        entry["queries"] += 1
        entry["total_pairs"] += n_pairs

    manifest = {
        "experiment": cfg["experiment"],
        "prompt_version": cfg["prompt_version"],
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(EXP_DIR),
        "queries_file": {
            "path": str(queries_frozen_jsonl.relative_to(EXP_DIR)),
            "count": len(queries),
            "sha256": sha256_file(queries_frozen_jsonl),
        },
        "slices": slice_manifest,
        "expected_workload": {
            "by_slice": slice_counts,
            "total_queries": len(queries),
            "total_pairs": total_pairs,
        },
    }
    manifest_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[3/3] Wrote manifest -> {manifest_json.relative_to(EXP_DIR)}")
    print(f"Total workload: {len(queries)} queries, {total_pairs:,} pairs")
    for sname, info in slice_counts.items():
        print(f"  - {sname:24s}: {info['queries']:2d} queries x {info['pairs_per_query']:6,} = {info['total_pairs']:7,}")


if __name__ == "__main__":
    main()

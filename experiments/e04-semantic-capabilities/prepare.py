"""Freeze task semantics, field projections, labels, and reuse identities."""
import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E2 = ROOT / "experiments/e02-semceb-oracle"
sys.path.insert(0, str(E2 / "src"))
from prompts import (SYSTEM_PROMPT_FILTER, SYSTEM_PROMPT_JOIN, build_filter_prompt,
                     build_join_prompt, extract_filter_columns, extract_join_columns, render_field_value)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def field_text(row, cols):
    return "\n".join(f"{c}: {render_field_value(c, row[c])}" for c in cols)


def prepare(output, config):
    output.mkdir(parents=True, exist_ok=False)
    qs = {q["id"]: {k: v for k, v in q.items() if k != "embeddings"}
          for q in map(json.loads, (E2 / "data/queries_89.jsonl").read_text().splitlines())}
    ids = config["development_queries"] + config["verification_queries"]
    table_names = {qs[q]["left_table"] for q in ids} | {qs[q]["right_table"] for q in ids if qs[q]["right_table"]}
    tables = {name: pd.read_parquet(E2 / "data/slices" / f"{name}.parquet") for name in table_names}
    cohort = sorted(np.random.default_rng(config["seed"]).choice(len(tables['products_sf100']), size=config['join_cohort_rows'], replace=False).tolist())
    tasks, views = [], {}
    for qid in ids:
        q = qs[qid]
        left = tables[q["left_table"]]
        if q["op"] == "filter":
            indices = sorted(np.random.default_rng(config["seed"] + qid).choice(len(left), size=config["filter_rows"], replace=False).tolist())
            pairs = [(left.iloc[i], None) for i in indices]
            lc, rc = extract_filter_columns(q), []
        else:
            right = tables[q["right_table"]]
            pairs = [(left.iloc[i], right.iloc[j]) for i in cohort for j in cohort]
            _, lc, _, rc = extract_join_columns(q)
        for number, (l, r) in enumerate(pairs):
            left_text, right_text = field_text(l, lc), field_text(r, rc) if r is not None else None
            user = build_filter_prompt(q, l) if r is None else build_join_prompt(q, l, r)
            system = SYSTEM_PROMPT_FILTER if r is None else SYSTEM_PROMPT_JOIN
            content = user.split("[Task]", 1)[0].rstrip()
            task = {"task_id": f"q{qid:03d}_t{number:03d}", "query_id": qid, "op": q["op"],
                    "split": "development" if qid in config["development_queries"] else "verification",
                    "left_doc_id": str(l.doc_id), "right_doc_id": str(r.doc_id) if r is not None else None,
                    "left_text": left_text, "right_text": right_text, "content": content,
                    "condition": content.split("\n\n", 1)[0].removeprefix("[Condition]\n"),
                    "llm_messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "rules": system.split("4. Keep your reasoning", 1)[0].strip(),
                    "label_qwen": None, "label_deterministic": None}
            if qid == 10:
                details = json.loads(str(l.details_json))
                ranks = details.get("Best Sellers Rank", {})
                valid = [float(str(v).replace(",", "")) for v in ranks.values()] if isinstance(ranks, dict) else []
                task["label_deterministic"] = int(any(0 < v <= 500 for v in valid))
            for side, row, cols, text in [("left", l, lc, left_text), ("right", r, rc, right_text)]:
                if row is None:
                    continue
                key = digest({"doc_id": str(row.doc_id), "fields": cols, "text": text})
                task[f"{side}_view_id"] = key
                if q["op"] == "join":
                    views[key] = {"view_id": key, "doc_id": str(row.doc_id), "fields": cols, "text": text}
            tasks.append(task)
    # Labels are read after the selection above, never used in inputs or sampling.
    labels = pd.read_parquet(E2 / "outputs/dataset/filter_labels.parquet")
    label_map = {(int(r.query_id), str(r.left_doc_id)): int(r.verdict) for r in labels.itertuples()}
    for t in tasks:
        if t["op"] == "filter":
            t["label_qwen"] = label_map.get((t["query_id"], t["left_doc_id"]))
    fingerprint = json.loads((E2 / "outputs/raw/run_manifest.json").read_text())["run_fingerprint"]
    snapshots = []
    for qid in [q for q in ids if qs[q]["op"] == "join"]:
        path = E2 / f"outputs/raw/Q{qid:03d}.jsonl"
        size = path.stat().st_size
        wanted = {(t["left_doc_id"], t["right_doc_id"]): t for t in tasks if t["query_id"] == qid}
        h = hashlib.sha256()
        with path.open("rb") as f:
            remaining = size
            while remaining:
                line = f.readline(remaining)
                remaining -= len(line)
                h.update(line)
                if not line.endswith(b"\n"):
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = rec.get("left_doc_id"), rec.get("right_doc_id")
                if key in wanted and rec.get("query_id") == qid and rec.get("run_fingerprint") == fingerprint and rec.get("verdict") in (0, 1):
                    wanted[key]["label_qwen"] = rec["verdict"]
        snapshots.append({"path": str(path.relative_to(ROOT)), "bytes": size, "sha256": h.hexdigest(), "run_fingerprint": fingerprint})
    (output / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2))
    (output / "views.json").write_text(json.dumps(list(views.values()), ensure_ascii=False, indent=2))
    manifest = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "config": config,
                "queries": {qid: qs[qid] for qid in ids}, "tasks_sha256": sha(output / "tasks.json"),
                "views_sha256": sha(output / "views.json"), "code_hashes": {p.name: sha(p) for p in HERE.glob('*.py')},
                "prompt_source_sha256": sha(E2 / "src/prompts.py"), "reference_snapshots": snapshots,
                "filter_labels_sha256": sha(E2 / "outputs/dataset/filter_labels.parquet"),
                "tables": {name: sha(E2 / "data/slices" / f"{name}.parquet") for name in table_names},
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "semceb_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "references/repos/SemCEB", text=True).strip(),
                "notes": "Shared records across query splits intentional; Qwen agreement is protocol alignment, not human-grounded accuracy."}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"tasks": len(tasks), "labeled": sum(t['label_qwen'] is not None for t in tasks),
                      "views": len(views), "join_cohort": [str(tables['products_sf100'].iloc[i].doc_id) for i in cohort]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--config", type=Path, default=HERE / "config/exploration-v1.json")
    a = p.parse_args()
    prepare(a.output, json.loads(a.config.read_text()))

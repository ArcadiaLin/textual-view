"""Frozen development-only k=1..7 crossover probe, no candidate pruning."""
import argparse
import datetime
import json
import random
from pathlib import Path

from cost_lab import AuditedClient, digest, file_hash, load_credentials
from semceb_pilot import ROOT, build_payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("development", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    m = json.loads((a.development / "manifest.json").read_text())
    tasks = json.loads((a.development / "tasks.json").read_text())
    plan = []
    for entry in tasks:
        if entry["query"]["op"] != "filter":
            continue
        for k in range(1, 8):
            for joint in [False, True]:
                group = entry["tasks"][:k]
                plan.append({"metadata": {"query_id": entry["query"]["id"],
                             "mode": "joint" if joint else "fanout", "size": k, "joint": joint,
                             "task_ids": [t["task_id"] for t in group]},
                             "payload": build_payload(entry["query"], group, m["model"], joint=joint)})
    random.Random(42).shuffle(plan)
    for i, item in enumerate(plan):
        item["metadata"]["plan_id"] = i
    manifest = {"prepared_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "purpose": "development-only fanout vs complete configuration overhead crossover",
                "selection": "first k frozen development filter tasks, k=1..7, no labels used",
                "plan_sha256": digest(plan), "source_tasks_sha256": file_hash(a.development / "tasks.json"),
                "code_hashes": {name: file_hash(Path(__file__).parent / name) for name in ["cost_lab.py", "semceb_pilot.py", Path(__file__).name]},
                "planned_http_attempts": len(plan), "automatic_retries": 0,
                "concurrency": 1, "cache": "local result-cache bypassed; service state uncontrolled"}
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (a.output / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    load_credentials(ROOT / ".env")
    client = AuditedClient(a.output / "requests.jsonl", a.output / "response_cache", len(plan))
    for item in plan:
        r = client.call(item["payload"], item["metadata"])
        print(json.dumps({"query": item["metadata"]["query_id"], "mode": item["metadata"]["mode"],
                          "size": item["metadata"]["size"], "tokens": r.get("reported_input_tokens"),
                          "error": r.get("error_type")}), flush=True)


if __name__ == "__main__":
    main()

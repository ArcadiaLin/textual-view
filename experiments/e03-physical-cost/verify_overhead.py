"""Confirm the development-derived encoding overhead on separate query inputs.

The formula is specific to build_payload's exact templates and k<=7. It was
observed post hoc in the development crossover and frozen here before these calls.
"""
import argparse
import datetime
import json
import random
from pathlib import Path

from cost_lab import AuditedClient, digest, file_hash, load_credentials
from semceb_pilot import ROOT, build_payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("validation_inputs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    source = json.loads((a.validation_inputs / "tasks.json").read_text())
    model = json.loads((a.validation_inputs / "manifest.json").read_text())["model"]
    plan = []
    for entry in source:
        if entry["query"]["op"] != "filter":
            continue
        for k in [3, 5, 7]:
            for joint in [False, True]:
                ts = entry["tasks"][:k]
                plan.append({"metadata": {"query_id": entry["query"]["id"], "size": k,
                             "mode": "joint" if joint else "fanout", "joint": joint,
                             "task_ids": [t["task_id"] for t in ts],
                             "predicted_joint_extra_tokens": (7 * k + 4) * 2 ** k - 88 * k + 58},
                             "payload": build_payload(entry["query"], ts, model, joint=joint)})
    random.Random(42).shuffle(plan)
    for i, item in enumerate(plan):
        item["metadata"]["plan_id"] = i
    manifest = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "scope": "independent-input confirmation of template-specific encoding overhead; no universal tokenizer claim",
                "frozen_formula": "joint minus fanout = (7k+4)*2**k - 88k + 58",
                "source_input_sha256": file_hash(a.validation_inputs / "tasks.json"),
                "plan_hash": digest(plan), "planned_http_attempts": len(plan),
                "source_sha256": file_hash(__file__),
                "payload_builder_sha256": file_hash(Path(__file__).parent / "semceb_pilot.py")}
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (a.output / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    load_credentials(ROOT / ".env")
    client = AuditedClient(a.output / "requests.jsonl", a.output / "response_cache", len(plan))
    for item in plan:
        r = client.call(item["payload"], item["metadata"])
        print(json.dumps({"query": item["metadata"]["query_id"], "size": item["metadata"]["size"],
                          "mode": item["metadata"]["mode"], "tokens": r.get("reported_input_tokens"),
                          "error": r.get("error_type")}), flush=True)


if __name__ == "__main__":
    main()

"""Execute a previously derived model-optimal star plan, recording calibration scope."""
import argparse
import datetime
import json
from pathlib import Path

from cost_lab import AuditedClient, digest, file_hash, load_credentials
from semceb_pilot import ROOT, build_payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("calibration", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    m = json.loads((a.calibration / "manifest.json").read_text())
    tasks = json.loads((a.calibration / "tasks.json").read_text())
    structure = json.loads((a.calibration / "structural.json").read_text())
    plan = []
    for entry in structure["star_orientation"]:
        if "plan" not in entry:
            continue
        task = next(t for t in tasks if t["query"]["id"] == entry["query_id"])
        for star in entry["plan"]["stars"]:
            group = [task["tasks"][i] for i in star["edges"]]
            plan.append({"metadata": {"query_id": entry["query_id"], "mode": "mincut_star", "layout": star["side"],
                                      "joint": False, "task_ids": [t["task_id"] for t in group]},
                         "payload": build_payload(task["query"], group, m["model"], star["side"])})
    for i, item in enumerate(plan):
        item["metadata"]["plan_id"] = i
    manifest = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "status": "model-plan verification using measured calibration components, not end-to-end savings",
                "plan_hash": digest(plan), "calibration_structure_sha256": file_hash(a.calibration / "structural.json"),
                "code_hashes": {name: file_hash(Path(__file__).parent / name) for name in ["cost_lab.py", "semceb_pilot.py", "star_planner.py", Path(__file__).name]},
                "predicted_tokens": {str(e["query_id"]): e["plan"]["cost"] for e in structure["star_orientation"] if "plan" in e}}
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (a.output / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    load_credentials(ROOT / ".env")
    client = AuditedClient(a.output / "requests.jsonl", a.output / "response_cache", len(plan))
    for item in plan:
        r = client.call(item["payload"], item["metadata"])
        print(json.dumps({"query": item["metadata"]["query_id"], "layout": item["metadata"]["layout"],
                          "tokens": r.get("reported_input_tokens"), "error": r.get("error_type")}), flush=True)


if __name__ == "__main__":
    main()

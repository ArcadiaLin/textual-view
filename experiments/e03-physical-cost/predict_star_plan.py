"""Choose and execute held-out Join stars using development coefficients only.

No validation responses, Qwen labels, or measured validation component costs
are read by the planner. Capacity must accommodate every incident edge here.
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from analyze import features
from cost_lab import AuditedClient, digest, file_hash, load_credentials
from semceb_pilot import ROOT, build_payload
from star_planner import plan_stars


def main():
    p = argparse.ArgumentParser()
    p.add_argument("development", type=Path)
    p.add_argument("validation_inputs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    trained = json.loads((a.development / "analysis.json").read_text())["model"]
    beta = np.array(trained["coefficients"])
    inputs = json.loads((a.validation_inputs / "tasks.json").read_text())
    model = json.loads((a.development / "manifest.json").read_text())["model"]
    plan, decisions = [], []
    for entry in inputs:
        q, tasks = entry["query"], entry["tasks"]
        if q["op"] != "join":
            continue
        ls, rs, edges = {}, {}, []
        for t in tasks:
            branches = {}
            for side in ["left", "right"]:
                payload = build_payload(q, [t], model, side)
                f = features(payload)
                setup = beta[0] + beta[1] * f[1]
                branch = beta[2] * f[2] + beta[3] * f[3]
                (ls if side == "left" else rs)[t[f"{side}_doc_id"]] = float(setup)
                branches[side] = float(branch)
            edges.append({"left": t["left_doc_id"], "right": t["right_doc_id"], "left_cost": branches["left"], "right_cost": branches["right"]})
        result = plan_stars(ls, rs, edges)
        decisions.append({"query_id": q["id"], "model_plan": result,
                          "predicted_all_left": sum(ls.values()) + sum(e["left_cost"] for e in edges),
                          "predicted_all_right": sum(rs.values()) + sum(e["right_cost"] for e in edges)})
        for star in result["stars"]:
            group = [tasks[i] for i in star["edges"]]
            payload = build_payload(q, group, model, star["side"])
            plan.append({"metadata": {"query_id": q["id"], "mode": "predicted_mincut_star", "layout": star["side"],
                                      "joint": False, "task_ids": [t["task_id"] for t in group],
                                      "predicted_input_tokens": float(features(payload) @ beta)}, "payload": payload})
    for i, item in enumerate(plan):
        item["metadata"]["plan_id"] = i
    manifest = {"prepared_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "status": "prospective cost-only held-out plan; quality diagnostic, not guaranteed",
                "training_analysis_sha256": file_hash(a.development / "analysis.json"),
                "validation_input_sha256": file_hash(a.validation_inputs / "tasks.json"),
                "model": trained, "plan_hash": digest(plan), "decisions": decisions,
                "code_hashes": {name: file_hash(Path(__file__).parent / name) for name in ["cost_lab.py", "analyze.py", "semceb_pilot.py", "star_planner.py", Path(__file__).name]}}
    (a.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (a.output / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    load_credentials(ROOT / ".env")
    client = AuditedClient(a.output / "requests.jsonl", a.output / "response_cache", len(plan))
    for item in plan:
        r = client.call(item["payload"], item["metadata"])
        print(json.dumps({"query": item["metadata"]["query_id"], "layout": item["metadata"]["layout"],
                          "predicted": item["metadata"]["predicted_input_tokens"],
                          "observed": r.get("reported_input_tokens"), "error": r.get("error_type")}), flush=True)


if __name__ == "__main__":
    main()

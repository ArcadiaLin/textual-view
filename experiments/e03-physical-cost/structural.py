"""Check shared-input algebra and diagnose minimum-cut orientation plans.

Setup inferred from k=2 is tested on k=4 of the same anchor: this is an
algebraic consistency check, not a free end-to-end estimator or unseen-query test.
"""
import argparse
import collections
import json
from pathlib import Path

from star_planner import plan_stars


def analyze(path):
    records = [json.loads(s) for s in (path / "requests.jsonl").read_text().splitlines()]
    # Keep one successful observation per original plan action; all attempts
    # remain in requests.jsonl and are included by analyze.py's execution ledger.
    actions = {r["metadata"]["plan_id"]: r for r in records if "parsed" in r and r["source"] == "live"
               and "repeat" not in r["metadata"]["mode"]}
    tasks = json.loads((path / "tasks.json").read_text())
    diagnostics, orientation = [], []
    for entry in tasks:
        qid = entry["query"]["id"]
        index = {t["task_id"]: t for t in entry["tasks"]}
        setups, branches = {}, {}
        for layout in (["left", "right"] if entry["query"]["op"] == "join" else ["left"]):
            singles = {}
            for r in actions.values():
                m = r["metadata"]
                if m["query_id"] == qid and m["mode"] == f"single_{layout}":
                    singles[m["task_ids"][0]] = r["reported_input_tokens"]
            by_anchor = collections.defaultdict(list)
            for r in actions.values():
                m = r["metadata"]
                if m["query_id"] == qid and m["mode"] == f"fanout_{layout}_k2" and all(k in singles for k in m["task_ids"]):
                    anchor = index[m["task_ids"][0]][f"{layout}_doc_id"] if entry["query"]["op"] == "join" else "filter"
                    by_anchor[anchor].append(sum(singles[k] for k in m["task_ids"]) - r["reported_input_tokens"])
            for anchor, values in by_anchor.items():
                setup = sum(values) / len(values)
                setups[layout, anchor] = setup
                local = {k: v for k, v in singles.items() if (entry["query"]["op"] == "filter" or index[k][f"{layout}_doc_id"] == anchor)}
                for key, total in local.items():
                    branches[layout, key] = total - setup
                predictions = []
                for r in actions.values():
                    m = r["metadata"]
                    if m["query_id"] == qid and m["mode"] == f"fanout_{layout}_k4" and all(k in local for k in m["task_ids"]):
                        predicted = sum(local[k] for k in m["task_ids"]) - (len(m["task_ids"]) - 1) * setup
                        predictions.append({"predicted": predicted, "observed": r["reported_input_tokens"], "error": predicted - r["reported_input_tokens"]})
                diagnostics.append({"query_id": qid, "layout": layout, "anchor": anchor,
                                    "k2_setup_observations": values, "inferred_setup": setup,
                                    "k4_predictions": predictions})
        if entry["query"]["op"] == "join":
            ls = {a: s for (side, a), s in setups.items() if side == "left"}
            rs = {a: s for (side, a), s in setups.items() if side == "right"}
            if len(branches) != 2 * len(index):
                orientation.append({"query_id": qid, "status": "incomplete calibration observations"})
                continue
            edges = [{"left": t["left_doc_id"], "right": t["right_doc_id"],
                      "left_cost": branches["left", k], "right_cost": branches["right", k]} for k, t in index.items()]
            plan = plan_stars(ls, rs, edges)
            orientation.append({"query_id": qid, "plan": plan,
                                "all_left": sum(ls.values()) + sum(e["left_cost"] for e in edges),
                                "all_right": sum(rs.values()) + sum(e["right_cost"] for e in edges),
                                "note": "Model optimum with measured component costs; no capacity, quality or calibration overhead constraint."})
    result = {"shared_input_checks": diagnostics, "star_orientation": orientation}
    (path / "structural.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    analyze(p.parse_args().output)

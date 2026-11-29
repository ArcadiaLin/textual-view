"""Reproduce cross-run resource, crossover, and prospective planner summaries."""
import argparse
import collections
import json
from pathlib import Path

from analyze import features, scores
from cost_lab import file_hash


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    root = a.root
    runs = ["pilot-v1-development", "pilot-v1-validation", "joint-crossover-v1", "mincut-verification-v1", "predicted-mincut-v1", "overhead-confirmation-v1"]
    ledger = []
    all_rows = {}
    for name in runs:
        rows = read(root / name / "requests.jsonl")
        all_rows[name] = rows
        live = [r for r in rows if r.get("source") == "live"]
        known_tokens = sum(r.get("reported_input_tokens") or 0 for r in live)
        ledger.append({"run": name, "http_attempts": sum(r.get("http_attempts", 0) for r in rows),
                       "failed_attempts": sum("error_type" in r for r in live),
                       "known_input_tokens": known_tokens,
                       "unknown_usage_attempts": sum(r.get("reported_input_tokens") is None for r in live),
                       "paid_list_price_scenario_usd_known_usage": known_tokens * .1 / 1e6,
                       "actual_paid_usd": None, "serial_http_seconds": sum(r.get("seconds", 0) for r in live),
                       "trace_sha256": file_hash(root / name / "requests.jsonl") if rows else None})
    crossover = []
    successful = {(r["metadata"]["query_id"], r["metadata"]["size"], r["metadata"]["mode"]): r
                  for r in all_rows["joint-crossover-v1"] if "parsed" in r}
    for qid in [0, 30]:
        for k in range(1, 8):
            fan, joint = successful.get((qid, k, "fanout")), successful.get((qid, k, "joint"))
            if fan is not None and joint is not None:
                baseline = scores(fan)
                pred = scores(joint)
                crossover.append({"query_id": qid, "size": k, "options": 2 ** k,
                                  "fanout_tokens": fan["reported_input_tokens"], "joint_tokens": joint["reported_input_tokens"],
                                  "joint_extra_tokens": joint["reported_input_tokens"] - fan["reported_input_tokens"],
                                  "hard_flips": sum((pred[t] >= .5) != (baseline[t] >= .5) for t in pred)})
    prospective = []
    groups = collections.defaultdict(dict)
    for r in all_rows["pilot-v1-validation"]:
        groups[r["metadata"]["query_id"], r["metadata"]["mode"]].update(scores(r))
    result_rows = all_rows["predicted-mincut-v1"]
    for qid in sorted({r["metadata"]["query_id"] for r in result_rows}):
        rows = [r for r in result_rows if r["metadata"]["query_id"] == qid]
        pred = {k: v for r in rows for k, v in scores(r).items()}
        base = groups[qid, "single_left"]
        keys = sorted(set(pred) & set(base))
        matched_flips = 0
        for r in rows:
            side = r["metadata"]["layout"]
            ref = groups[qid, f"single_{side}"]
            matched_flips += sum((v >= .5) != (ref[k] >= .5) for k, v in scores(r).items() if k in ref)
        predicted = sum(r["metadata"]["predicted_input_tokens"] for r in rows)
        actual = sum(r.get("reported_input_tokens") or 0 for r in rows)
        prospective.append({"query_id": qid, "calls": len(rows), "predicted_tokens": predicted,
                            "actual_tokens": actual, "relative_error": abs(predicted - actual) / actual if actual else None,
                            "compared_to_single_left": len(keys),
                            "flips_vs_single_left": sum((pred[k] >= .5) != (base[k] >= .5) for k in keys),
                            "flips_vs_matching_single_layout": matched_flips})
    overhead = []
    confirmed = {(r["metadata"]["query_id"], r["metadata"]["size"], r["metadata"]["mode"]): r
                 for r in all_rows["overhead-confirmation-v1"] if "parsed" in r}
    for qid in [1, 49]:
        for k in [3, 5, 7]:
            fan, joint = confirmed.get((qid, k, "fanout")), confirmed.get((qid, k, "joint"))
            if fan is not None and joint is not None:
                predicted = joint["metadata"]["predicted_joint_extra_tokens"]
                observed = joint["reported_input_tokens"] - fan["reported_input_tokens"]
                overhead.append({"query_id": qid, "size": k, "predicted_delta": predicted,
                                 "observed_delta": observed, "error": predicted - observed})
    fanout_comparisons = []
    predictor_validation = None
    for run in ["pilot-v1-development", "pilot-v1-validation"]:
        groups_local = collections.defaultdict(dict)
        for r in all_rows[run]:
            groups_local[r["metadata"]["query_id"], r["metadata"]["mode"]].update(scores(r))
        for (qid, mode), pred in sorted(groups_local.items()):
            if mode not in ["fanout_left_k2", "fanout_left_k4", "fanout_right_k2"]:
                continue
            base = groups_local[qid, "single_right" if "right" in mode else "single_left"]
            keys = set(pred) & set(base)
            fanout_comparisons.append({"run": run, "query_id": qid, "mode": mode,
                                       "compared": len(keys), "exact_score_matches": sum(pred[k] == base[k] for k in keys)})
    training_path = root / "pilot-v1-development/analysis.json"
    if training_path.exists():
        beta = json.loads(training_path.read_text())["model"]["coefficients"]
        usable = {r["metadata"]["plan_id"]: r for r in all_rows["pilot-v1-validation"] if "parsed" in r
                  and r.get("source") == "live" and not r["metadata"]["joint"]
                  and "repeat" not in r["metadata"]["mode"] and r.get("reported_input_tokens") is not None}
        observed = sum(r["reported_input_tokens"] for r in usable.values())
        errors = sum(abs(sum(float(f) * b for f, b in zip(features(r["payload"]), beta)) - r["reported_input_tokens"]) for r in usable.values())
        predictor_validation = {"calls": len(usable), "wape": errors / observed if observed else None}
    structure_path = root / "pilot-v1-validation/structural.json"
    if structure_path.exists():
        oracle = {r["query_id"]: r for r in json.loads(structure_path.read_text())["star_orientation"] if "plan" in r}
        for r in prospective:
            if r["query_id"] in oracle:
                o = oracle[r["query_id"]]
                r.update(measured_component_oracle_tokens=o["plan"]["cost"],
                         measured_all_left_tokens=o["all_left"], measured_all_right_tokens=o["all_right"],
                         cost_regret_vs_measured_component_oracle=r["actual_tokens"] - o["plan"]["cost"])
    result = {"ledger": ledger, "crossover": crossover, "prospective": prospective,
              "overhead_confirmation": overhead, "summary_source_sha256": file_hash(__file__),
              "fanout_comparisons": fanout_comparisons, "resource_predictor_validation": predictor_validation,
              "price_source": "https://aistudio.google.com/docs/models/gemini-decision-1#pricing",
              "price_checked_date": "2026-11-29",
              "cost_scope": "Successful known usage at paid list price; missing failed-attempt usage is unknown. Account invoice unknown. Runs may overlap; summed per-call seconds is not makespan."}
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

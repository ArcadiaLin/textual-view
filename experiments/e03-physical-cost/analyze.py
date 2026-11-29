"""Summarize live measurements and test a frozen linear resource predictor.

All figures are exploratory; API usage counts are never assumed to be invoices.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
from pathlib import Path

import numpy as np

from cost_lab import joint_marginals, partition_dp


def features(payload):
    return np.array([1., len(payload["input"]),
                     sum(len(json.dumps(q, ensure_ascii=False)) for q in payload["questions"].values()),
                     len(payload["questions"])])


def nnls_small(x, y):
    """Enumerate active faces: exact small nonnegative least squares (4 columns)."""
    best = (float(np.dot(y, y)), np.zeros(x.shape[1]))
    for size in range(1, x.shape[1] + 1):
        for subset in itertools.combinations(range(x.shape[1]), size):
            part = np.linalg.lstsq(x[:, subset], y, rcond=None)[0]
            if np.any(part < -1e-9):
                continue
            beta = np.zeros(x.shape[1])
            beta[list(subset)] = np.maximum(part, 0)
            residual = float(np.sum((x @ beta - y) ** 2))
            if residual < best[0]:
                best = residual, beta
    return best[1]


def fit(records):
    usable = [r for r in records if r.get("parsed") is not None
              and r.get("reported_input_tokens") is not None and r.get("source") == "live"
              and not r["metadata"]["joint"] and "repeat" not in r["metadata"]["mode"]]
    x = np.array([features(r["payload"]) for r in usable])
    y = np.array([r["reported_input_tokens"] for r in usable], dtype=float)
    if len(usable) < 5:
        return None
    beta = nnls_small(x, y)
    return {"feature_names": ["intercept", "input_characters", "question_json_characters", "question_count"],
            "coefficients": beta.tolist(), "training_calls": len(usable),
            "training_wape": float(np.sum(abs(x @ beta - y)) / max(sum(y), 1)),
            "note": "Usage predictor for nonjoint layouts only; not a billing, latency or quality model."}


def scores(record):
    m = record["metadata"]
    if "parsed" not in record:
        return {}
    if m["joint"]:
        return dict(zip(m["task_ids"], joint_marginals(record["parsed"]["joint"], len(m["task_ids"]))))
    return record["parsed"]


def classification(pred, ref):
    keys = [k for k in pred if ref.get(k) is not None]
    tp = sum(pred[k] >= .5 and ref[k] == 1 for k in keys)
    fp = sum(pred[k] >= .5 and ref[k] == 0 for k in keys)
    fn = sum(pred[k] < .5 and ref[k] == 1 for k in keys)
    tn = sum(pred[k] < .5 and ref[k] == 0 for k in keys)
    return {"labeled": len(keys), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def analyze(path, training=None):
    records = [json.loads(s) for s in (path / "requests.jsonl").read_text().splitlines()]
    manifest = json.loads((path / "manifest.json").read_text())
    reference = {r["task_id"]: r["qwen_label"] for r in json.loads((path / "reference.json").read_text())}
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["metadata"]["query_id"], r["metadata"]["mode"]].append(r)
    model = json.loads((training / "analysis.json").read_text())["model"] if training else fit(records)
    beta = np.array(model["coefficients"]) if model else None
    summaries = []
    for (qid, mode), rows in sorted(groups.items()):
        predicted = {k: v for r in rows for k, v in scores(r).items()}
        baseline_mode = "single_right" if "right" in mode else "single_left"
        baseline = {k: v for r in groups.get((qid, baseline_mode), []) for k, v in scores(r).items()}
        matching = sorted(set(predicted) & set(baseline))
        known_input = [r["reported_input_tokens"] for r in rows if r.get("reported_input_tokens") is not None]
        known_output = [r["reported_output_tokens"] for r in rows if r.get("reported_output_tokens") is not None]
        summary = {"query_id": qid, "mode": mode, "observations": len(rows),
                   "successful": sum("parsed" in r for r in rows), "http_attempts": sum(r.get("http_attempts", 0) for r in rows),
                   "logical_verdicts": len(predicted),
                   "reported_input_tokens": sum(known_input) if known_input else None,
                   "input_usage_missing": len(rows) - len(known_input),
                   "reported_output_tokens": sum(known_output) if known_output else None,
                   "serial_seconds": sum(r.get("seconds", 0) for r in rows),
                   "payload_bytes": sum(r.get("serialized_payload_bytes", 0) for r in rows), "usd": None,
                   "baseline_compared": len(matching),
                   "baseline_hard_flips": sum((predicted[k] >= .5) != (baseline[k] >= .5) for k in matching),
                   "baseline_probability_mae": sum(abs(predicted[k] - baseline[k]) for k in matching) / len(matching) if matching else None,
                   "qwen_alignment": classification(predicted, reference)}
        if beta is not None and not rows[0]["metadata"]["joint"] and all(r["source"] == "live" for r in rows):
            summary["predicted_input_tokens"] = sum(float(features(r["payload"]) @ beta) for r in rows)
        summaries.append(summary)
    # A cost-only shortest path on the actually measured interval action set.
    # This is not an adaptive execution result or an out-of-sample quality guarantee.
    plans = []
    frozen = json.loads((path / "tasks.json").read_text())
    for entry in frozen:
        task_ids = [t["task_id"] for t in entry["tasks"]]
        qid = entry["query"]["id"]
        index = {key: i for i, key in enumerate(task_ids)}
        options = collections.defaultdict(list)
        for r in records:
            m = r["metadata"]
            if (m["query_id"] != qid or r.get("reported_input_tokens") is None
                    or "parsed" not in r or m["mode"] not in ["single_left", "fanout_left_k2", "fanout_left_k4", "joint_left_k2", "joint_left_k4"]):
                continue
            indices = sorted(index[k] for k in m["task_ids"])
            if indices != list(range(indices[0], indices[-1] + 1)):
                continue
            options[indices[0]].append({"stop": indices[-1] + 1, "cost": r["reported_input_tokens"], "risk": 0,
                                        "mode": m["mode"], "plan_id": m["plan_id"]})
        result = partition_dp(len(task_ids), lambda i: options[i])
        plans.append({"query_id": qid, "measured_cost_oracle": result,
                      "note": "Post-hoc lower bound over measured contiguous actions; quality unconstrained, not deployable savings."})
    cv = []
    if not training:
        for qid in sorted({r["metadata"]["query_id"] for r in records}):
            local = fit([r for r in records if r["metadata"]["query_id"] != qid])
            if not local:
                continue
            b = np.array(local["coefficients"])
            held = [r for r in records if r["metadata"]["query_id"] == qid and "parsed" in r
                    and not r["metadata"]["joint"] and r["source"] == "live"
                    and "repeat" not in r["metadata"]["mode"] and r.get("reported_input_tokens") is not None]
            cv.append({"query_id": qid, "calls": len(held),
                       "wape": sum(abs(float(features(r["payload"]) @ b) - r["reported_input_tokens"]) for r in held) / max(sum(r["reported_input_tokens"] for r in held), 1)})
    result = {"status": "exploratory-physical-cost", "manifest_plan_hash": manifest["plan_hash"],
              "total_http_attempts": sum(r.get("http_attempts", 0) for r in records),
              "errors": sum("error_type" in r for r in records), "model": model,
              "training_run": str(training) if training else None, "leave_one_query_out": cv,
              "summaries": summaries, "interval_plans": plans}
    (path / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    lines = ["# Physical cost pilot", "", "Exploratory; service cache uncontrolled; USD unknown. All repetitions bypass local result cache except explicit replays.", "",
             "| Query | Mode | HTTP | Verdicts | Input tok | Flips vs matching single | Probability MAE |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['query_id']} | {s['mode']} | {s['http_attempts']} | {s['logical_verdicts']} | {s['reported_input_tokens']} | {s['baseline_hard_flips']} / {s['baseline_compared']} | {s['baseline_probability_mae']} |")
    (path / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"http_attempts": result["total_http_attempts"], "errors": result["errors"], "model": model, "leave_one_query_out": cv}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--training", type=Path)
    a = p.parse_args()
    analyze(a.output, a.training)

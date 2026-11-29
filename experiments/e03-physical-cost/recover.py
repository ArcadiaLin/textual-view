"""Explicit, single-attempt completion of failed planned live observations.

Original failures stay in the ledger. No hidden retry loop or changed payload.
"""
import argparse
import datetime
import json
from pathlib import Path

from cost_lab import AuditedClient, file_hash, load_credentials


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    load_credentials(root / ".env")
    plan = json.loads((a.output / "plan.json").read_text())
    rows = [json.loads(s) for s in (a.output / "requests.jsonl").read_text().splitlines()]
    done = {r["metadata"]["plan_id"] for r in rows if "parsed" in r}
    wanted = [r for r in plan if r["metadata"]["plan_id"] not in done and not r["metadata"].get("replay")]
    intents = a.output / "attempts.jsonl"
    attempted = len(intents.read_text().splitlines()) if intents.exists() else 0
    mpath = a.output / f"recovery-{attempted:04d}.json"
    mpath.write_text(json.dumps({"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                               "plan_ids": [r["metadata"]["plan_id"] for r in wanted],
                               "source_sha256": file_hash(__file__), "policy": "one explicitly recorded attempt per missing live observation"}, indent=2))
    client = AuditedClient(a.output / "requests.jsonl", a.output / "response_cache", attempted + len(wanted))
    client.attempts = attempted
    for r in wanted:
        meta = {**r["metadata"], "explicit_recovery": True}
        rec = client.call(r["payload"], meta)
        print(json.dumps({"plan_id": meta["plan_id"], "error": rec.get("error_type"), "tokens": rec.get("reported_input_tokens")}), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Repair missing (verdict=null) records using extended repair token budget while preserving full audit trail."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from src.llm_client import CallRecord, EndpointWorker, LLMConfig  # noqa: E402
from src.prompts import (  # noqa: E402
    PROMPT_VERSION,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    build_filter_prompt,
    build_join_prompt,
    parse_verdict,
)
from src.provenance import (  # noqa: E402
    freeze_or_verify_run_manifest,
    read_jsonl_records,
    repair_jsonl_append_boundary,
    verify_data_manifest,
)


async def repair_one_query(
    q: dict,
    tables: dict[str, pd.DataFrame],
    raw_path: Path,
    evidence_path: Path,
    worker: EndpointWorker,
    model: str,
    prompt_version: str,
    run_fingerprint: str,
    repair_max_tokens: int,
    tail_chars: int,
) -> dict:
    repair_jsonl_append_boundary(raw_path, evidence_path)
    records, _ = read_jsonl_records(raw_path)

    # Index latest record per key & identify already-completed keys
    done_keys: set[tuple[str, str]] = set()
    latest_failed: dict[tuple[str, str], dict] = {}
    for rec in records:
        if rec.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(f"Fingerprint mismatch in {raw_path}")
        key = (str(rec["left_doc_id"]), str(rec.get("right_doc_id", "")))
        if rec.get("verdict") in (0, 1):
            done_keys.add(key)
        else:
            latest_failed[key] = rec

    left_df = tables[q["left_table"]]
    left_map = {str(row["doc_id"]): row for _, row in left_df.iterrows()}
    right_map = (
        {str(row["doc_id"]): row for _, row in tables[q["right_table"]].iterrows()}
        if q["right_table"]
        else {}
    )

    if q["op"] == "filter":
        missing_keys = [(lid, "") for lid in left_map if (lid, "") not in done_keys]
    else:
        missing_keys = [
            (lid, rid)
            for lid in left_map
            for rid in right_map
            if (lid, rid) not in done_keys
        ]

    if not missing_keys:
        return {"query_id": q["id"], "missing": 0, "fixed": 0, "still_failed": 0}

    sys_prompt = SYSTEM_PROMPT_FILTER if q["op"] == "filter" else SYSTEM_PROMPT_JOIN
    fixed = 0
    still_failed = 0
    write_lock = asyncio.Lock()

    async def process_key(key: tuple[str, str]) -> None:
        nonlocal fixed, still_failed
        lid, rid = key
        if q["op"] == "filter":
            user_prompt = build_filter_prompt(q, left_map[lid])
        else:
            user_prompt = build_join_prompt(q, left_map[lid], right_map[rid])

        prev = latest_failed.get(key)
        prev_calls = list(prev.get("calls", [])) if prev else []
        initial_call = next((c for c in prev_calls if c.get("call_type") == "initial"), None)

        if initial_call is not None:
            reasoning = initial_call.get("reasoning_content") or ""
            tail = reasoning[-tail_chars:] if reasoning else ""
            repair_user = (
                f"{user_prompt}\n\n[Partial Reasoning]\n{tail}\n\n"
                "Do NOT explain. Output ONLY one XML tag and nothing else: "
                "<answer>TRUE</answer> or <answer>FALSE</answer>."
            )
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": repair_user},
                ],
                "temperature": 0.0,
                "max_tokens": repair_max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            t0 = time.perf_counter()
            async with worker._sem:
                data = await worker._post_chat(payload)
            dt = time.perf_counter() - t0
            ext_call = worker._extract_call_record("repair_extended", data, dt)
            all_calls = prev_calls + [ext_call.to_dict()]
            verdict = ext_call.parsed_verdict
            finish_reason = ext_call.finish_reason
            initial_verdict = prev.get("initial_verdict")
            elapsed_s = round(float(prev.get("elapsed_s", 0.0)) + dt, 3)
        else:
            # No prior initial call exists; run full judge
            res = await worker.judge(sys_prompt, user_prompt)
            assert res is not None
            all_calls = [c.to_dict() for c in res.calls]
            verdict = res.verdict
            finish_reason = res.finish_reason
            initial_verdict = res.initial_verdict
            elapsed_s = res.elapsed_s

        rec = {
            "query_id": int(q["id"]),
            "slice": q["slice"],
            "left_doc_id": lid,
            "right_doc_id": rid,
            "verdict": verdict,
            "initial_verdict": initial_verdict,
            "repaired": True,
            "repair_pass": f"extended_{repair_max_tokens}",
            "finish_reason": finish_reason,
            "prompt_tokens": sum(int(c.get("prompt_tokens", 0)) for c in all_calls),
            "cached_tokens": sum(int(c.get("cached_tokens", 0)) for c in all_calls),
            "completion_tokens": sum(int(c.get("completion_tokens", 0)) for c in all_calls),
            "elapsed_s": elapsed_s,
            "endpoint": worker.url,
            "model": model,
            "prompt_version": prompt_version,
            "run_fingerprint": run_fingerprint,
            "calls": all_calls,
        }
        async with write_lock:
            with raw_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if verdict in (0, 1):
                fixed += 1
            else:
                still_failed += 1

    await asyncio.gather(*(process_key(k) for k in missing_keys))
    return {"query_id": q["id"], "missing": len(missing_keys), "fixed": fixed, "still_failed": still_failed}


async def main_async(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    llm_yaml = cfg["llm"]

    data_manifest = verify_data_manifest(EXP_DIR, cfg)
    slices_dir = (EXP_DIR / paths["slices_dir"]).resolve()
    queries_path = (EXP_DIR / paths["queries_frozen_jsonl"]).resolve()
    raw_dir = (EXP_DIR / paths["raw_outputs_dir"]).resolve()
    evidence_path = raw_dir / "corrupted_evidence.jsonl"

    run_fingerprint, _ = freeze_or_verify_run_manifest(raw_dir, cfg, data_manifest, allow_create=False)
    queries = [json.loads(l) for l in queries_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.phase is not None:
        queries = [q for q in queries if int(q["phase"]) == args.phase]
    if args.query_ids:
        qids = {int(x.strip()) for x in args.query_ids.split(",") if x.strip()}
        queries = [q for q in queries if int(q["id"]) in qids]

    needed_tables = {q["left_table"] for q in queries} | {q["right_table"] for q in queries if q["right_table"]}
    tables = {name: pd.read_parquet(slices_dir / f"{name}.parquet") for name in sorted(needed_tables)}

    llm_cfg = LLMConfig(
        model=llm_yaml["model"],
        temperature=float(llm_yaml["temperature"]),
        max_tokens=int(llm_yaml["max_tokens"]),
        enable_thinking=bool(llm_yaml["enable_thinking"]),
        repair_on_truncation=True,
        repair_max_tokens=args.repair_max_tokens,
        repair_reasoning_tail_chars=int(llm_yaml["repair_reasoning_tail_chars"]),
        timeout_s=float(llm_yaml["timeout_s"]),
    )
    ep = llm_yaml["endpoints"][0]
    worker = EndpointWorker(ep["url"], min(int(ep["concurrency"]), 32), llm_cfg)
    try:
        if not await worker.check_health():
            raise RuntimeError(f"Endpoint unhealthy: {worker.url}")

        tot_missing = tot_fixed = tot_failed = 0
        for q in queries:
            raw_path = raw_dir / f"Q{int(q['id']):03d}.jsonl"
            res = await repair_one_query(
                q=q,
                tables=tables,
                raw_path=raw_path,
                evidence_path=evidence_path,
                worker=worker,
                model=llm_cfg.model,
                prompt_version=str(cfg.get("prompt_version", PROMPT_VERSION)),
                run_fingerprint=run_fingerprint,
                repair_max_tokens=args.repair_max_tokens,
                tail_chars=int(llm_yaml["repair_reasoning_tail_chars"]),
            )
            if res["missing"] > 0:
                print(f"  Q{int(q['id']):03d} ({q['slice']}): missing={res['missing']} -> fixed={res['fixed']}, still_failed={res['still_failed']}")
            tot_missing += res["missing"]
            tot_fixed += res["fixed"]
            tot_failed += res["still_failed"]
        print(f"TOTAL REPAIR: missing={tot_missing}, fixed={tot_fixed}, still_failed={tot_failed}")
    finally:
        await worker.aclose()


def main() -> None:
    ap = argparse.ArgumentParser(description="Repair missing verdict=null records with extended token budget.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    ap.add_argument("--phase", type=int, choices=[1, 2], default=1)
    ap.add_argument("--query-ids", type=str, default=None)
    ap.add_argument("--repair-max-tokens", type=int, default=128)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

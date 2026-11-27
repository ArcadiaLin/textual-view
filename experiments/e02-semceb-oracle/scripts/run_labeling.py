#!/usr/bin/env python3
"""Step 2: Resumable, KV-cache-friendly, stop-safe async oracle labeling runner for E2."""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from src.llm_client import EndpointWorker, JudgeResult, LLMConfig  # noqa: E402
from src.prompts import (  # noqa: E402
    PROMPT_VERSION,
    SYSTEM_PROMPT_FILTER,
    SYSTEM_PROMPT_JOIN,
    build_filter_prompt,
    build_join_prompt,
)
from src.provenance import (  # noqa: E402
    freeze_or_verify_run_manifest,
    read_jsonl_records,
    repair_jsonl_append_boundary,
    verify_data_manifest,
)


def load_done_keys(
    jsonl_path: Path,
    *,
    expected_query_id: int | None = None,
    expected_slice: str | None = None,
    expected_fingerprint: str | None = None,
    expected_model: str | None = None,
    expected_prompt_version: str | None = None,
) -> set[tuple[str, str]]:
    """Load completed (left_doc_id, right_doc_id) keys and reject provenance mismatches."""
    done: set[tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done

    records, _corrupted = read_jsonl_records(jsonl_path)
    for rec in records:
        if expected_query_id is not None and int(rec.get("query_id", -1)) != int(expected_query_id):
            raise RuntimeError(
                f"Mismatched query_id in {jsonl_path}: found {rec.get('query_id')}, expected {expected_query_id}"
            )
        if expected_slice is not None and rec.get("slice") != expected_slice:
            raise RuntimeError(
                f"Mismatched slice in {jsonl_path}: found {rec.get('slice')}, expected {expected_slice}"
            )
        if expected_fingerprint is not None and rec.get("run_fingerprint") != expected_fingerprint:
            raise RuntimeError(
                f"Mismatched run_fingerprint in {jsonl_path}: "
                f"found {rec.get('run_fingerprint')}, expected {expected_fingerprint}"
            )
        if expected_model is not None and rec.get("model") != expected_model:
            raise RuntimeError(
                f"Mismatched model in {jsonl_path}: found {rec.get('model')}, expected {expected_model}"
            )
        if expected_prompt_version is not None and rec.get("prompt_version") != expected_prompt_version:
            raise RuntimeError(
                f"Mismatched prompt_version in {jsonl_path}: "
                f"found {rec.get('prompt_version')}, expected {expected_prompt_version}"
            )
        if rec.get("verdict") in (0, 1):
            done.add((str(rec["left_doc_id"]), str(rec.get("right_doc_id", ""))))
    return done


def format_record(
    q: dict,
    left_doc_id: str,
    right_doc_id: str,
    res: JudgeResult,
    model: str,
    prompt_version: str,
    run_fingerprint: str,
) -> dict:
    rec = {
        "query_id": int(q["id"]),
        "slice": q["slice"],
        "left_doc_id": left_doc_id,
        "right_doc_id": right_doc_id,
        "verdict": res.verdict,
        "initial_verdict": res.initial_verdict,
        "repaired": res.repaired,
        "finish_reason": res.finish_reason,
        "prompt_tokens": res.prompt_tokens,
        "cached_tokens": res.cached_tokens,
        "completion_tokens": res.completion_tokens,
        "elapsed_s": res.elapsed_s,
        "endpoint": res.endpoint,
        "model": model,
        "prompt_version": prompt_version,
        "run_fingerprint": run_fingerprint,
        "calls": [c.to_dict() for c in res.calls],
    }
    if res.error is not None:
        rec["error"] = res.error
    return rec


async def _run_bounded_pool(
    items: list,
    concurrency: int,
    stop_event: asyncio.Event,
    handler,
) -> None:
    """Process items with a bounded queue and fixed worker coroutines that honor stop_event."""
    if not items or stop_event.is_set():
        return
    q: asyncio.Queue = asyncio.Queue(maxsize=max(1, concurrency * 2))
    sentinel = object()

    async def producer() -> None:
        for item in items:
            if stop_event.is_set():
                break
            await q.put(item)
        for _ in range(concurrency):
            await q.put(sentinel)

    async def consumer() -> None:
        while True:
            item = await q.get()
            try:
                if item is sentinel:
                    return
                if stop_event.is_set():
                    continue
                await handler(item)
            finally:
                q.task_done()

    prod_task = asyncio.create_task(producer())
    cons_tasks = [asyncio.create_task(consumer()) for _ in range(concurrency)]
    await asyncio.gather(prod_task, *cons_tasks)


async def run_filter_query(
    q: dict,
    df: pd.DataFrame,
    out_path: Path,
    evidence_path: Path,
    workers: list[EndpointWorker],
    model: str,
    prompt_version: str,
    run_fingerprint: str,
    limit: int | None,
    stop_event: asyncio.Event,
) -> dict:
    repair_jsonl_append_boundary(out_path, evidence_path)
    done = load_done_keys(
        out_path,
        expected_query_id=int(q["id"]),
        expected_slice=q["slice"],
        expected_fingerprint=run_fingerprint,
        expected_model=model,
        expected_prompt_version=prompt_version,
    )
    rows = df.iloc[:limit] if limit else df
    pending = [row for _, row in rows.iterrows() if (str(row["doc_id"]), "") not in done]

    total_target = len(rows)
    already_done = total_target - len(pending)
    if not pending:
        return {
            "query_id": q["id"],
            "slice": q["slice"],
            "target": total_target,
            "skipped": already_done,
            "processed": 0,
            "ok": 0,
            "pos": 0,
            "repaired": 0,
            "err": 0,
            "wall_s": 0.0,
            "cache_hit_pct": 0.0,
        }

    t0 = time.perf_counter()
    stats = {"processed": 0, "ok": 0, "pos": 0, "repaired": 0, "err": 0, "pt": 0, "cached": 0, "ct": 0}
    write_lock = asyncio.Lock()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        pbar = tqdm(
            total=total_target,
            initial=already_done,
            desc=f"Q{int(q['id']):03d} [{q['slice']}]",
            unit="row",
            dynamic_ncols=True,
        )

        async def handle_one(worker: EndpointWorker, row: pd.Series) -> None:
            if stop_event.is_set():
                return
            prompt = build_filter_prompt(q, row)
            res = await worker.judge(SYSTEM_PROMPT_FILTER, prompt, stop_event=stop_event)
            if res is None:
                return
            rec = format_record(q, str(row["doc_id"]), "", res, model, prompt_version, run_fingerprint)
            async with write_lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["processed"] += 1
                if stats["processed"] % 32 == 0:
                    fh.flush()
                if res.verdict in (0, 1):
                    stats["ok"] += 1
                    stats["pos"] += int(res.verdict)
                else:
                    stats["err"] += 1
                if res.repaired:
                    stats["repaired"] += 1
                stats["pt"] += res.prompt_tokens
                stats["cached"] += res.cached_tokens
                stats["ct"] += res.completion_tokens
                pbar.update(1)

        total_w = sum(w.concurrency for w in workers)
        chunks: list[tuple[EndpointWorker, list[pd.Series]]] = []
        offset = 0
        for idx, w in enumerate(workers):
            if idx == len(workers) - 1:
                sub = pending[offset:]
            else:
                k = int(round(len(pending) * (w.concurrency / total_w)))
                sub = pending[offset : offset + k]
                offset += k
            if sub:
                chunks.append((w, sub))

        async def run_chunk(worker: EndpointWorker, sub_rows: list[pd.Series]) -> None:
            # Warm up 2 distinct items sequentially so UnifiedRadixCache splits and
            # checkpoints the shared Mamba prefix node before high-concurrency fan-out.
            for w_row in sub_rows[:2]:
                if stop_event.is_set():
                    return
                await handle_one(worker, w_row)
            if len(sub_rows) > 2 and not stop_event.is_set():
                await _run_bounded_pool(
                    sub_rows[2:],
                    concurrency=worker.concurrency,
                    stop_event=stop_event,
                    handler=lambda r: handle_one(worker, r),
                )

        await asyncio.gather(*(run_chunk(w, sub) for w, sub in chunks))
        fh.flush()
        pbar.close()

    wall = time.perf_counter() - t0
    return {
        "query_id": q["id"],
        "slice": q["slice"],
        "target": total_target,
        "skipped": already_done,
        "processed": stats["processed"],
        "ok": stats["ok"],
        "pos": stats["pos"],
        "repaired": stats["repaired"],
        "err": stats["err"],
        "wall_s": round(wall, 2),
        "req_per_s": round(stats["processed"] / wall, 2) if wall > 0 else 0.0,
        "cache_hit_pct": round(100.0 * stats["cached"] / stats["pt"], 1) if stats["pt"] else 0.0,
    }


async def run_join_query(
    q: dict,
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    out_path: Path,
    evidence_path: Path,
    workers: list[EndpointWorker],
    model: str,
    prompt_version: str,
    run_fingerprint: str,
    limit: int | None,
    stop_event: asyncio.Event,
) -> dict:
    repair_jsonl_append_boundary(out_path, evidence_path)
    done = load_done_keys(
        out_path,
        expected_query_id=int(q["id"]),
        expected_slice=q["slice"],
        expected_fingerprint=run_fingerprint,
        expected_model=model,
        expected_prompt_version=prompt_version,
    )
    left_rows = [row for _, row in left_df.iterrows()]
    right_rows = [row for _, row in right_df.iterrows()]

    groups: list[tuple[pd.Series, list[pd.Series]]] = []
    total_target = 0
    already_done = 0
    for l_row in left_rows:
        l_id = str(l_row["doc_id"])
        pending_r: list[pd.Series] = []
        for r_row in right_rows:
            if limit is not None and total_target >= limit:
                break
            total_target += 1
            r_id = str(r_row["doc_id"])
            if (l_id, r_id) in done:
                already_done += 1
            else:
                pending_r.append(r_row)
        if pending_r:
            groups.append((l_row, pending_r))
        if limit is not None and total_target >= limit:
            break

    if not groups:
        return {
            "query_id": q["id"],
            "slice": q["slice"],
            "target": total_target,
            "skipped": already_done,
            "processed": 0,
            "ok": 0,
            "pos": 0,
            "repaired": 0,
            "err": 0,
            "wall_s": 0.0,
            "cache_hit_pct": 0.0,
        }

    t0 = time.perf_counter()
    stats = {"processed": 0, "ok": 0, "pos": 0, "repaired": 0, "err": 0, "pt": 0, "cached": 0, "ct": 0}
    write_lock = asyncio.Lock()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        pbar = tqdm(
            total=total_target,
            initial=already_done,
            desc=f"Q{int(q['id']):03d} [{q['slice']}]",
            unit="pair",
            dynamic_ncols=True,
        )

        async def handle_pair(worker: EndpointWorker, l_row: pd.Series, r_row: pd.Series) -> None:
            if stop_event.is_set():
                return
            prompt = build_join_prompt(q, l_row, r_row)
            res = await worker.judge(SYSTEM_PROMPT_JOIN, prompt, stop_event=stop_event)
            if res is None:
                return
            rec = format_record(
                q, str(l_row["doc_id"]), str(r_row["doc_id"]), res, model, prompt_version, run_fingerprint
            )
            async with write_lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["processed"] += 1
                if stats["processed"] % 32 == 0:
                    fh.flush()
                if res.verdict in (0, 1):
                    stats["ok"] += 1
                    stats["pos"] += int(res.verdict)
                else:
                    stats["err"] += 1
                if res.repaired:
                    stats["repaired"] += 1
                stats["pt"] += res.prompt_tokens
                stats["cached"] += res.cached_tokens
                stats["ct"] += res.completion_tokens
                pbar.update(1)

        group_q: asyncio.Queue[tuple[pd.Series, list[pd.Series]]] = asyncio.Queue()
        for g in groups:
            group_q.put_nowait(g)

        async def worker_loop(worker: EndpointWorker) -> None:
            while not stop_event.is_set():
                try:
                    l_row, r_list = group_q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    for w_r in r_list[:2]:
                        if stop_event.is_set():
                            return
                        await handle_pair(worker, l_row, w_r)
                    if len(r_list) > 2 and not stop_event.is_set():
                        await _run_bounded_pool(
                            r_list[2:],
                            concurrency=worker.concurrency,
                            stop_event=stop_event,
                            handler=lambda r, lr=l_row: handle_pair(worker, lr, r),
                        )
                finally:
                    group_q.task_done()

        await asyncio.gather(*(worker_loop(w) for w in workers))
        fh.flush()
        pbar.close()

    wall = time.perf_counter() - t0
    return {
        "query_id": q["id"],
        "slice": q["slice"],
        "target": total_target,
        "skipped": already_done,
        "processed": stats["processed"],
        "ok": stats["ok"],
        "pos": stats["pos"],
        "repaired": stats["repaired"],
        "err": stats["err"],
        "wall_s": round(wall, 2),
        "req_per_s": round(stats["processed"] / wall, 2) if wall > 0 else 0.0,
        "cache_hit_pct": round(100.0 * stats["cached"] / stats["pt"], 1) if stats["pt"] else 0.0,
    }


async def main_async(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    llm_yaml = cfg["llm"]

    # P1-1: Verify frozen data manifest and freeze/verify run configuration fingerprint
    data_manifest = verify_data_manifest(EXP_DIR, cfg)
    slices_dir = (EXP_DIR / paths["slices_dir"]).resolve()
    queries_path = (EXP_DIR / paths["queries_frozen_jsonl"]).resolve()
    raw_dir = (EXP_DIR / paths["raw_outputs_dir"]).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = raw_dir / "corrupted_evidence.jsonl"

    run_fingerprint, _run_manifest = freeze_or_verify_run_manifest(raw_dir, cfg, data_manifest, allow_create=True)
    print(f"Verified frozen manifest & run_fingerprint={run_fingerprint[:16]}...")

    queries = [json.loads(l) for l in queries_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.phase is not None:
        queries = [q for q in queries if int(q["phase"]) == args.phase]
    if args.slice:
        allowed = set(args.slice.split(","))
        queries = [q for q in queries if q["slice"] in allowed]
    if args.query_ids:
        qids = {int(x.strip()) for x in args.query_ids.split(",") if x.strip()}
        queries = [q for q in queries if int(q["id"]) in qids]

    if not queries:
        print("No queries matched the provided filters.")
        return

    needed_tables = {q["left_table"] for q in queries} | {q["right_table"] for q in queries if q["right_table"]}
    tables = {name: pd.read_parquet(slices_dir / f"{name}.parquet") for name in sorted(needed_tables)}

    llm_cfg = LLMConfig(
        model=llm_yaml["model"],
        temperature=float(llm_yaml["temperature"]),
        max_tokens=int(llm_yaml["max_tokens"]),
        enable_thinking=bool(llm_yaml["enable_thinking"]),
        repair_on_truncation=bool(llm_yaml["repair_on_truncation"]),
        repair_max_tokens=int(llm_yaml["repair_max_tokens"]),
        repair_reasoning_tail_chars=int(llm_yaml["repair_reasoning_tail_chars"]),
        timeout_s=float(llm_yaml["timeout_s"]),
        max_retries=int(llm_yaml["max_retries"]),
        retry_backoff_s=float(llm_yaml["retry_backoff_s"]),
    )

    ep_specs = llm_yaml["endpoints"]
    if args.endpoint:
        ep_specs = [{"url": args.endpoint, "concurrency": args.concurrency or ep_specs[0]["concurrency"]}]
    elif args.concurrency:
        ep_specs = [{"url": e["url"], "concurrency": args.concurrency} for e in ep_specs]

    workers = [EndpointWorker(e["url"], int(e["concurrency"]), llm_cfg) for e in ep_specs]

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        for w in workers:
            ok = await w.check_health()
            if not ok:
                raise RuntimeError(f"Endpoint unhealthy: {w.url}")
            print(f"Endpoint healthy: {w.url} (concurrency={w.concurrency})")

        prompt_version = cfg.get("prompt_version", PROMPT_VERSION)
        print(f"Starting labeling for {len(queries)} queries (prompt_version={prompt_version})...")

        for q in queries:
            if stop_event.is_set():
                print("Stop signal received; exiting cleanly.")
                break
            out_path = raw_dir / f"Q{int(q['id']):03d}.jsonl"
            if q["op"] == "filter":
                summary = await run_filter_query(
                    q,
                    tables[q["left_table"]],
                    out_path,
                    evidence_path,
                    workers,
                    llm_cfg.model,
                    prompt_version,
                    run_fingerprint,
                    args.limit_per_query,
                    stop_event,
                )
            else:
                summary = await run_join_query(
                    q,
                    tables[q["left_table"]],
                    tables[q["right_table"]],
                    out_path,
                    evidence_path,
                    workers,
                    llm_cfg.model,
                    prompt_version,
                    run_fingerprint,
                    args.limit_per_query,
                    stop_event,
                )
            print("  SUMMARY:", json.dumps(summary, ensure_ascii=False))
    finally:
        for w in workers:
            await w.aclose()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E2 homogeneous oracle labeling.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    ap.add_argument("--phase", type=int, choices=[1, 2], default=None, help="1=Filter(49), 2=Join(40)")
    ap.add_argument("--slice", type=str, default=None, help="Comma-separated slice names")
    ap.add_argument("--query-ids", type=str, default=None, help="Comma-separated query IDs, e.g. 10,63")
    ap.add_argument("--limit-per-query", type=int, default=None, help="Cap items per query (for smoke tests)")
    ap.add_argument("--endpoint", type=str, default=None, help="Override endpoint URL")
    ap.add_argument("--concurrency", type=int, default=None, help="Override per-endpoint concurrency")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

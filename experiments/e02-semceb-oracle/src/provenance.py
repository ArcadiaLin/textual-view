"""Run-configuration fingerprinting, manifest verification, and safe JSONL recovery."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .data_slices import sha256_file
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT_FILTER, SYSTEM_PROMPT_JOIN


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_run_config_snapshot(cfg: dict[str, Any], data_manifest: dict[str, Any]) -> dict[str, Any]:
    """Build a canonical snapshot of all parameters that affect label semantics."""
    llm = cfg["llm"]
    slices_sha = {
        name: info["sha256"]
        for name, info in sorted(data_manifest["slices"].items())
    }
    return {
        "experiment": cfg["experiment"],
        "seed": int(cfg["seed"]),
        "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
        "system_prompt_filter_sha256": sha256_text(SYSTEM_PROMPT_FILTER),
        "system_prompt_join_sha256": sha256_text(SYSTEM_PROMPT_JOIN),
        "queries_sha256": data_manifest["queries_file"]["sha256"],
        "slices_sha256": slices_sha,
        "llm": {
            "model": str(llm["model"]),
            "temperature": float(llm["temperature"]),
            "max_tokens": int(llm["max_tokens"]),
            "enable_thinking": bool(llm["enable_thinking"]),
            "repair_on_truncation": bool(llm["repair_on_truncation"]),
            "repair_max_tokens": int(llm["repair_max_tokens"]),
            "repair_reasoning_tail_chars": int(llm["repair_reasoning_tail_chars"]),
        },
    }


def compute_run_fingerprint(snapshot: dict[str, Any]) -> str:
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_data_manifest(exp_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Load data/manifest.json and verify all frozen input files still match their SHA256."""
    manifest_path = (exp_dir / cfg["paths"]["manifest_json"]).resolve()
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing frozen data manifest {manifest_path}. Run scripts/prepare_slices.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if int(manifest.get("seed", -1)) != int(cfg["seed"]):
        raise RuntimeError(
            f"Seed mismatch: config={cfg['seed']} vs manifest={manifest.get('seed')}"
        )

    q_info = manifest["queries_file"]
    q_path = (exp_dir / q_info["path"]).resolve()
    if not q_path.exists() or sha256_file(q_path) != q_info["sha256"]:
        raise RuntimeError(f"Frozen queries file checksum mismatch: {q_path}")

    for sname, sinfo in manifest["slices"].items():
        sp = (exp_dir / sinfo["path"]).resolve()
        if not sp.exists() or sha256_file(sp) != sinfo["sha256"]:
            raise RuntimeError(f"Frozen slice '{sname}' checksum mismatch: {sp}")

    return manifest


def freeze_or_verify_run_manifest(
    raw_dir: Path,
    cfg: dict[str, Any],
    data_manifest: dict[str, Any],
    allow_create: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Freeze run_manifest.json on first run, or strictly verify consistency on resume/build."""
    snapshot = build_run_config_snapshot(cfg, data_manifest)
    fingerprint = compute_run_fingerprint(snapshot)
    run_manifest_path = raw_dir / "run_manifest.json"

    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        existing_fp = existing.get("run_fingerprint")
        if existing_fp != fingerprint:
            raise RuntimeError(
                "Run configuration / input fingerprint mismatch against existing "
                f"{run_manifest_path}!\n"
                f"  existing={existing_fp}\n"
                f"  current ={fingerprint}\n"
                "Refusing to mix labels produced under different model, prompt, decoding, or slice settings."
            )
        return fingerprint, existing

    if not allow_create:
        return fingerprint, {"run_fingerprint": fingerprint, "snapshot": snapshot}

    raw_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": fingerprint,
        "snapshot": snapshot,
    }
    tmp = run_manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(run_manifest_path)
    return fingerprint, payload


def repair_jsonl_append_boundary(jsonl_path: Path, evidence_path: Path) -> list[dict[str, Any]]:
    """Preserve corrupted lines as evidence and ensure a clean newline boundary before appending.

    Does NOT delete bytes from the original file; if the file ends without a trailing newline
    (e.g. a crash mid-write), logs the truncated fragment to `evidence_path` and appends a single
    newline so subsequent writes never concatenate onto the corrupted fragment.
    """
    if not jsonl_path.exists():
        return []
    raw_bytes = jsonl_path.read_bytes()
    if not raw_bytes:
        return []

    corrupted: list[dict[str, Any]] = []
    lines = raw_bytes.splitlines(keepends=True)
    offset = 0
    for lineno, line_bytes in enumerate(lines, start=1):
        stripped = line_bytes.strip()
        if stripped:
            try:
                json.loads(stripped.decode("utf-8"))
            except Exception as exc:
                corrupted.append(
                    {
                        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                        "source_file": str(jsonl_path),
                        "line_number": lineno,
                        "byte_offset": offset,
                        "missing_trailing_newline": not line_bytes.endswith(b"\n"),
                        "error": str(exc),
                        "raw_text": line_bytes.decode("utf-8", errors="replace"),
                    }
                )
        offset += len(line_bytes)

    needs_newline = not raw_bytes.endswith(b"\n")
    if corrupted:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        with evidence_path.open("a", encoding="utf-8") as ef:
            for item in corrupted:
                ef.write(json.dumps(item, ensure_ascii=False) + "\n")
            ef.flush()

    if needs_newline:
        with jsonl_path.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()

    return corrupted


def read_jsonl_records(jsonl_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Unified JSONL reader shared by resume and dataset build.

    Returns (valid_records, corrupted_entries) without ever raising JSONDecodeError.
    """
    valid: list[dict[str, Any]] = []
    corrupted: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return valid, corrupted

    with jsonl_path.open("rb") as f:
        for lineno, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
                valid.append(obj)
            except Exception as exc:
                corrupted.append(
                    {
                        "line_number": lineno,
                        "error": str(exc),
                        "raw_text": raw_line.decode("utf-8", errors="replace")[:500],
                    }
                )
    return valid, corrupted

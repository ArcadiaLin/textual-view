"""Field-scoped direct LLM judge on saved SemStats sampling plans.

Reuses the exact plans_single.json produced by SemStats (same strata, sampled doc_ids,
and extrapolation weights), but formats each (query, doc) prompt using ONLY the exact
columns referenced by that SemCEB query's raw_filter template (preventing field leakage).
"""
import argparse
import hashlib
import json
import re
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "references" / "repos" / "SemanticCardinalityEstimation" / "src"))

from data import sha256_file, write_json  # noqa: E402
from judge import ATTEMPTS, REPAIR_MESSAGE, parse_binary  # noqa: E402
from llm import LLM  # noqa: E402

SYSTEM_PROMPT = (
    "You will be shown a claim or filter condition together with the exact record fields "
    "referenced by the query.\n"
    "Determine whether the claim is true for the given fields.\n"
    "Base your judgment strictly on the provided fields.\n"
    "Answer with only 0 or 1."
)

SYSTEM_PROMPT_THINK = (
    "You are a precise data-filtering judge.\n"
    "Given a filter condition and the specific record fields referenced by the query, "
    "decide whether the record satisfies the condition.\n\n"
    "Rules:\n"
    "1. Base your decision strictly on the provided record fields. Do not assume facts not supported by the fields.\n"
    "2. Check every constraint in the condition carefully (entity type, numeric thresholds, comparisons, and cross-field requirements).\n"
    "3. Pay special attention to NEGATION conditions (e.g., \"does not mention X\", \"not for kids\"):\n"
    "   - If the condition states that X is NOT mentioned and the provided fields indeed do not mention X, then the condition is SATISFIED -> output TRUE.\n"
    "   - Only output FALSE if the condition is violated.\n"
    "4. Keep your reasoning concise (at most 2-3 short steps), then end your final response with exactly one tag:\n"
    "   <answer>TRUE</answer>\n"
    "   or\n"
    "   <answer>FALSE</answer>"
)

THINK_REPAIR_MESSAGE = (
    "Output only the final verdict tag: <answer>TRUE</answer> or <answer>FALSE</answer>. "
    "Do not add any other text."
)

ANSWER_TAG_RE = re.compile(r"<answer>\s*(TRUE|FALSE)\s*</answer>", re.IGNORECASE)
SCOPE_PREFIX_RE = re.compile(r"^Based only on the fields? [^:]+:\s*", re.IGNORECASE)

COLUMN_LABELS = {
    "product_title": "Title",
    "subtitle": "Subtitle",
    "author": "Author",
    "features_json": "Features",
    "description_json": "Description",
    "details_json": "Details",
    "review_title": "Review Title",
    "review_text": "Review Text",
    "rating": "Rating",
    "verified_purchase": "Verified Purchase",
    "helpful_vote": "Helpful Votes",
}


def load_records(path: Path) -> dict[str, dict[str, str]]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["doc_id"]] = rec["fields"]
    return out


def format_scoped_prompt(raw_filter: str, fields: dict[str, str]) -> str:
    return raw_filter.format(**fields) + "\n\nAnswer with only 0 or 1."


def render_field_value(col: str, val: str) -> str:
    """Losslessly render JSON-encoded product columns into clean readable text."""
    text = (val or "").strip()
    if not text:
        return "(empty)"
    if not col.endswith("_json"):
        return text
    try:
        obj = json.loads(text)
    except Exception:
        return text
    if isinstance(obj, list):
        items = [str(x).strip() for x in obj if str(x).strip()]
        if not items:
            return "(empty)"
        if col == "features_json":
            return "\n".join(f"- {item}" for item in items)
        return "\n".join(items)
    if isinstance(obj, dict):
        if not obj:
            return "(empty)"
        lines = []
        for k, v in obj.items():
            if isinstance(v, dict):
                lines.append(f"- {k}:")
                for sk, sv in v.items():
                    lines.append(f"  - {sk}: {sv}")
            elif isinstance(v, list):
                joined = ", ".join(str(x).strip() for x in v if str(x).strip())
                lines.append(f"- {k}: {joined}")
            else:
                lines.append(f"- {k}: {v}")
        return "\n".join(lines)
    return str(obj)


def extract_clean_condition(predicate: str) -> str:
    """Remove the leading 'Based only on the field(s) ...:' wrapper for structured prompts."""
    return SCOPE_PREFIX_RE.sub("", predicate.strip()).strip()


def format_think_prompt(predicate: str, columns: list[str], fields: dict[str, str]) -> str:
    condition = extract_clean_condition(predicate)
    unique_cols = list(dict.fromkeys(columns))
    blocks = []
    for col in unique_cols:
        label = COLUMN_LABELS.get(col, col)
        rendered = render_field_value(col, fields.get(col, ""))
        blocks.append(f"### {label} ({col})\n{rendered}")
    fields_text = "\n\n".join(blocks)
    return (
        f"[Condition]\n{condition}\n\n"
        f"[Record Fields]\n{fields_text}\n\n"
        "[Task]\nDoes the record above satisfy the [Condition] based strictly on the provided [Record Fields]?\n"
        "End with <answer>TRUE</answer> or <answer>FALSE</answer>."
    )


def parse_bool_tag(text: str) -> int | None:
    matches = ANSWER_TAG_RE.findall(text or "")
    if not matches:
        return None
    return 1 if matches[-1].upper() == "TRUE" else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="Path to SemStats YAML config")
    ap.add_argument("--plans", required=True, help="Path to saved plans_single.json from eval_mlp")
    ap.add_argument("--queries", required=True, help="Path to data/<table>/queries/single.json")
    ap.add_argument("--records", required=True, help="Path to data/<table>/corpus/records.jsonl")
    ap.add_argument("--out", required=True, help="Path to output directory for estimates_single.json")
    ap.add_argument("--mode", choices=("binary", "think"), default="binary",
                    help="binary: legacy 0/1 no-thinking mode; think: thinking mode + clean JSON + <answer>TRUE|FALSE</answer>")
    ap.add_argument("--max-tokens", type=int, default=768,
                    help="Max completion tokens (reasoning + answer) for --mode think")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    plans_path = Path(args.plans)
    plans = json.loads(plans_path.read_text(encoding="utf-8"))["rows"]
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    records = load_records(Path(args.records))

    if len(plans) != len(queries):
        raise ValueError(f"Plan count {len(plans)} != query count {len(queries)}")
    for p, q in zip(plans, queries):
        if p["query"] != q["query"]:
            raise ValueError(f"Plan/query mismatch at {q['case_id']}")

    lc = cfg["llm"]
    cache_path = out_dir / ("llm_scoped_think_cache.jsonl" if args.mode == "think" else "llm_scoped_cache.jsonl")
    extra_body = dict(lc.get("extra_body") or {})
    if args.mode == "think":
        ctk = dict(extra_body.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = True
        extra_body["chat_template_kwargs"] = ctk
    llm = LLM(
        lc["base_url"],
        lc["model"],
        cache_path=cache_path,
        workers=lc.get("workers", 16),
        timeout=600,
        extra_body=extra_body,
    )

    by_doc = defaultdict(set)
    for qi, p in enumerate(plans):
        for g in p["groups"]:
            for doc_id in g["docs"]:
                by_doc[doc_id].add(qi)

    groups = [[(doc_id, qi) for qi in sorted(qis)] for doc_id, qis in sorted(by_doc.items())]
    total_unique = sum(len(g) for g in groups)
    total_draws = sum(len(g["docs"]) for p in plans for g in p["groups"])
    print(
        f"[scoped_llm:{args.mode}] {len(queries)} queries, {total_draws} draws, "
        f"{total_unique} unique judgements, {len(groups)} distinct docs",
        flush=True,
    )

    t0 = time.time()
    lock = threading.Lock()
    stats = {
        "done": 0,
        "format_repairs": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "truncated_reasoning": 0,
    }
    audit_path = out_dir / "format_repairs.jsonl"

    def chat_raw(messages, max_tokens: int, enable_thinking: bool) -> tuple[str, str]:
        """Call chat completions directly to safely handle reasoning_content + caching."""
        ctk = {"enable_thinking": enable_thinking}
        key_blob = json.dumps(
            [llm.model, messages, 0.0, max_tokens, ctk],
            ensure_ascii=False,
            sort_keys=True,
        )
        key = hashlib.sha256(key_blob.encode("utf-8")).hexdigest()[:32]
        with llm._lock:
            if key in llm.cache:
                llm.hits += 1
                cached = llm.cache[key]
                return cached[0], cached[1]
        payload = {
            "model": llm.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "n": 1,
            "chat_template_kwargs": ctk,
        }
        out = llm._post("/chat/completions", payload)
        msg = out["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        usage = out.get("usage") or {}
        with lock:
            stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        with llm._lock:
            llm.calls += 1
            llm.cache[key] = [content, reasoning]
            if llm.cache_path:
                llm.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(llm.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps([key, [content, reasoning]], ensure_ascii=False) + "\n")
        return content, reasoning

    def judge_one(item):
        doc_id, qi = item
        q = queries[qi]
        fields = records[doc_id]
        if args.mode == "binary":
            prompt = format_scoped_prompt(q["raw_filter"], fields)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            replies = []
            v = None
            for attempt in range(ATTEMPTS):
                raw = llm.chat(messages, temperature=0.0, max_tokens=1 if attempt == 0 else 8)[0]
                replies.append(raw)
                v = parse_binary(raw)
                if v is not None:
                    break
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": REPAIR_MESSAGE},
                ]
            if v is None:
                raise ValueError(f"No 0/1 verdict in {ATTEMPTS} attempts ({q['case_id']}, {doc_id}): {replies!r}")
        else:
            prompt = format_think_prompt(q["query"], q["columns"], fields)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_THINK},
                {"role": "user", "content": prompt},
            ]
            replies = []
            v = None
            attempt = 0
            content, reasoning = chat_raw(messages, max_tokens=args.max_tokens, enable_thinking=True)
            replies.append({"content": content, "reasoning_tail": reasoning[-200:]})
            v = parse_bool_tag(content)
            if v is None:
                attempt = 1
                if not content.strip() and reasoning.strip():
                    with lock:
                        stats["truncated_reasoning"] += 1
                summary_ctx = content.strip() or f"Draft reasoning: {reasoning[-600:]}"
                repair_msgs = messages + [
                    {"role": "assistant", "content": summary_ctx},
                    {"role": "user", "content": THINK_REPAIR_MESSAGE},
                ]
                for _ in range(ATTEMPTS - 1):
                    r_content, _ = chat_raw(repair_msgs, max_tokens=16, enable_thinking=False)
                    replies.append({"repair_content": r_content})
                    v = parse_bool_tag(r_content)
                    if v is not None:
                        break
                    repair_msgs = repair_msgs + [
                        {"role": "assistant", "content": r_content},
                        {"role": "user", "content": THINK_REPAIR_MESSAGE},
                    ]
            if v is None:
                raise ValueError(f"No <answer>TRUE|FALSE</answer> verdict ({q['case_id']}, {doc_id}): {replies!r}")

        with lock:
            stats["done"] += 1
            if attempt > 0:
                stats["format_repairs"] += 1
                with open(audit_path, "a", encoding="utf-8") as af:
                    af.write(
                        json.dumps(
                            {"case_id": q["case_id"], "doc_id": doc_id, "replies": replies, "verdict": v},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if stats["done"] % 200 == 0:
                print(f"  judged {stats['done']}/{total_unique}  {time.time() - t0:.0f}s", flush=True)
        return qi, doc_id, v

    verdicts = {}
    for res in llm.map_groups(groups, judge_one):
        for qi, doc_id, v in res:
            verdicts[(qi, doc_id)] = v

    rows = []
    for qi, (q, p) in enumerate(zip(queries, plans)):
        est = 0.0
        sampled = []
        for g in p["groups"]:
            docs = g["docs"]
            ws = g["w"]
            contribs = [verdicts[(qi, d)] for d in docs]
            est += float(np.dot(ws, contribs))
            sampled.extend(docs)
        rows.append({
            "case_id": q["case_id"],
            "query": q["query"],
            "predicates": list(q["predicates"]),
            "columns": list(q["columns"]),
            "estimate": float(est),
            "cand_size": p["cand_size"],
            "sample_size": len(sampled),
            "n_unique": len(set(sampled)),
            "n_strata": len(p["groups"]),
            "nodes": p["nodes"],
            "fallback": p["fallback"],
            "fallback_nodes": p["fallback_nodes"],
        })

    meta = {
        "judge": f"scoped_llm_{args.mode}",
        "mode": args.mode,
        "max_tokens": args.max_tokens if args.mode == "think" else 1,
        "llm": llm.model,
        "plans_path": str(plans_path),
        "plans_sha256": sha256_file(plans_path),
        "total_draws": total_draws,
        "total_unique_judgements": total_unique,
        "format_repairs": stats["format_repairs"],
        "truncated_reasoning": stats["truncated_reasoning"],
        "prompt_tokens": stats["prompt_tokens"],
        "completion_tokens": stats["completion_tokens"],
        "llm_new_calls": llm.calls,
        "llm_cache_hits": llm.hits,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    write_json(out_dir / "verdicts_single.json", [[qi, d, int(v)] for (qi, d), v in sorted(verdicts.items())])
    write_json(out_dir / "estimates_single.json", {"meta": meta, "rows": rows}, indent=1)
    write_json(out_dir / "meta.json", meta, indent=1)
    print(f"[scoped_llm:{args.mode}] done in {meta['elapsed_seconds']}s ({total_unique} unique judgements)", flush=True)


if __name__ == "__main__":
    main()

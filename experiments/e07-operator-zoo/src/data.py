"""Data loader for E2 SemCEB frozen slices, queries, gold labels, and exact prompt formatting."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
E2_DIR = REPO_ROOT / "experiments" / "e02-semceb-oracle"
E2_SLICES_DIR = E2_DIR / "data" / "slices"
E2_DATASET_DIR = E2_DIR / "outputs" / "dataset"

PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")
ANSWER_TAG_RE = re.compile(r"<answer>\s*(TRUE|FALSE)\s*</answer>", re.IGNORECASE)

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
    "user_id": "User ID",
}

SYSTEM_PROMPT_FILTER = (
    "You are a precise data-filtering judge. Decide whether the given record satisfies the filter condition.\n\n"
    "Rules:\n"
    "1. Rely strictly on the provided record fields; do not assume unsupported facts.\n"
    "2. Output TRUE only if all required constraints are supported by the fields; otherwise output FALSE.\n"
    "3. For negation conditions (e.g., 'does not mention X'), if X is absent from the provided fields, output TRUE.\n"
    "4. Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
)

SYSTEM_PROMPT_JOIN = (
    "You are a precise semantic-join judge. Decide whether the (Left, Right) record pair satisfies the join condition.\n\n"
    "Rules:\n"
    "1. Rely strictly on the provided Left and Right fields; do not assume unsupported facts.\n"
    "2. Respect the roles and direction of Left vs Right. Output TRUE only if the stated relationship holds; "
    "do not match merely because both belong to a similar broad category.\n"
    "3. For negation or difference conditions, verify them explicitly against both records.\n"
    "4. Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
)


def render_field_value(col: str, val: Any) -> str:
    text = "" if val is None or (isinstance(val, float) and pd.isna(val)) else str(val).strip()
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
        return "\n".join(f"- {x}" for x in items) if col == "features_json" else "\n".join(items)
    if isinstance(obj, dict):
        lines = []
        for k, v in obj.items():
            if isinstance(v, dict):
                lines.append(f"- {k}:")
                for sk, sv in v.items():
                    lines.append(f"  - {sk}: {sv}")
            elif isinstance(v, list):
                lines.append(f"- {k}: " + ", ".join(str(x).strip() for x in v if str(x).strip()))
            else:
                lines.append(f"- {k}: {v}")
        return "\n".join(lines) if lines else "(empty)"
    return str(obj)


def parse_dataset_aliases(datasets: list[str]) -> list[tuple[str, str]]:
    out = []
    for i, ds in enumerate(datasets):
        parts = re.split(r"\s+as\s+", ds, flags=re.IGNORECASE)
        table = parts[0].strip()
        alias = parts[1].strip() if len(parts) > 1 else f"t{i}"
        out.append((alias, table))
    return out


def extract_filter_columns(q: dict) -> list[str]:
    refs = PLACEHOLDER_RE.findall(q["filter"])
    return list(dict.fromkeys(c.split(".")[-1] for c in refs))


def extract_join_columns(q: dict) -> tuple[str, list[str], str, list[str]]:
    (l_alias, _), (r_alias, _) = parse_dataset_aliases(q["datasets"])
    refs = PLACEHOLDER_RE.findall(q["filter"])
    l_cols = list(dict.fromkeys(r.split(".")[1] for r in refs if r.startswith(f"{l_alias}.")))
    r_cols = list(dict.fromkeys(r.split(".")[1] for r in refs if r.startswith(f"{r_alias}.")))
    if not l_cols or not r_cols:
        raise ValueError(f"Failed to parse join columns for query {q['id']}: l={l_cols}, r={r_cols}")
    return l_alias, l_cols, r_alias, r_cols


def format_record_fields(cols: list[str], row: dict | pd.Series, prefix: str = "") -> str:
    blocks = []
    for c in cols:
        header = f"### {prefix}{c} ({COLUMN_LABELS.get(c, c)})" if prefix else f"### {COLUMN_LABELS.get(c, c)} ({c})"
        blocks.append(f"{header}\n{render_field_value(c, row[c])}")
    return "\n\n".join(blocks)


def build_filter_prompt(q: dict, row: dict | pd.Series) -> str:
    raw = q["filter"]
    cols = extract_filter_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", raw)
    return (
        f"[Condition]\n{cond}\n\n"
        f"[Record Fields]\n{format_record_fields(cols, row)}\n\n"
        "[Task]\nDoes the record satisfy [Condition] based strictly on [Record Fields]?\n"
        "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
    )


def build_join_prompt(q: dict, left_row: dict | pd.Series, right_row: dict | pd.Series) -> str:
    raw = q["filter"]
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", raw)
    l_text = format_record_fields(l_cols, left_row, prefix=f"{l_alias}.")
    r_text = format_record_fields(r_cols, right_row, prefix=f"{r_alias}.")
    return (
        f"[Condition]\n{cond}\n\n"
        f"[Left Record ({l_alias})]\n{l_text}\n\n"
        f"[Right Record ({r_alias})]\n{r_text}\n\n"
        "[Task]\nDoes the (Left, Right) record pair satisfy [Condition] based strictly on the fields above?\n"
        "Output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
    )


def parse_verdict(text: str | None) -> int | None:
    if not text:
        return None
    matches = ANSWER_TAG_RE.findall(text)
    if matches:
        return 1 if matches[-1].upper() == "TRUE" else 0
    # Fallback: bare TRUE/FALSE if model omitted tags
    stripped = text.strip().upper()
    if stripped in ("TRUE", "YES", "1"):
        return 1
    if stripped in ("FALSE", "NO", "0"):
        return 0
    return None


@lru_cache(maxsize=1)
def load_queries() -> dict[str, dict[str, Any]]:
    out = {}
    with open(E2_DIR / "data" / "queries_89.jsonl") as f:
        for line in f:
            q = json.loads(line)
            qid = f"Q{int(q['id']):03d}" if not str(q["id"]).startswith("Q") else str(q["id"])
            q["qid"] = qid
            out[qid] = q
    return out


@lru_cache(maxsize=8)
def load_slice(name: str) -> pd.DataFrame:
    return pd.read_parquet(E2_SLICES_DIR / f"{name}.parquet")


@lru_cache(maxsize=1)
def load_filter_labels() -> pd.DataFrame:
    df = pd.read_parquet(E2_DATASET_DIR / "filter_labels.parquet")
    return df


@lru_cache(maxsize=1)
def load_join_labels() -> pd.DataFrame:
    df = pd.read_parquet(E2_DATASET_DIR / "join_labels.parquet")
    return df


def _qid_to_int(qid: str | int) -> int:
    if isinstance(qid, int):
        return qid
    return int(str(qid).lstrip("Qq"))


def get_query_filter_labels(qid: str, doc_ids: list[str] | None = None) -> pd.DataFrame:
    df = load_filter_labels()
    qid_int = _qid_to_int(qid)
    sub = df[df["query_id"] == qid_int].copy()
    sub = sub.rename(columns={"left_doc_id": "doc_id", "verdict": "label"})
    if doc_ids is not None:
        id_set = set(doc_ids)
        sub = sub[sub["doc_id"].isin(id_set)].copy()
    return sub


def get_query_join_labels(
    qid: str,
    left_doc_ids: list[str] | None = None,
    right_doc_ids: list[str] | None = None,
) -> pd.DataFrame:
    df = load_join_labels()
    qid_int = _qid_to_int(qid)
    sub = df[df["query_id"] == qid_int].copy()
    sub = sub.rename(columns={"verdict": "label"})
    if left_doc_ids is not None:
        l_set = set(left_doc_ids)
        sub = sub[sub["left_doc_id"].isin(l_set)]
    if right_doc_ids is not None:
        r_set = set(right_doc_ids)
        sub = sub[sub["right_doc_id"].isin(r_set)]
    return sub.copy()

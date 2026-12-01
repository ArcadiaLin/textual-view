"""Prompt templates, lossless JSON rendering, and answer parsing for E2 labeling."""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

PROMPT_VERSION = "e2_v1_4rules"

ANSWER_TAG_RE = re.compile(r"<answer>\s*(TRUE|FALSE)\s*</answer>", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")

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
    "4. Keep your reasoning brief and output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
)

SYSTEM_PROMPT_JOIN = (
    "You are a precise semantic-join judge. Decide whether the (Left, Right) record pair satisfies the join condition.\n\n"
    "Rules:\n"
    "1. Rely strictly on the provided Left and Right fields; do not assume unsupported facts.\n"
    "2. Respect the roles and direction of Left vs Right. Output TRUE only if the stated relationship holds; "
    "do not match merely because both belong to a similar broad category.\n"
    "3. For negation or difference conditions, verify them explicitly against both records.\n"
    "4. Keep your reasoning brief and output ONLY: <answer>TRUE</answer> or <answer>FALSE</answer>."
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


def build_filter_prompt(q: dict, row: dict | pd.Series) -> str:
    raw = q["filter"]
    cols = extract_filter_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1).split('.')[-1]}]", raw)
    blocks = [f"### {COLUMN_LABELS.get(c, c)} ({c})\n{render_field_value(c, row[c])}" for c in cols]
    return (
        f"[Condition]\n{cond}\n\n"
        f"[Record Fields]\n" + "\n\n".join(blocks) + "\n\n"
        "[Task]\nDoes the record satisfy [Condition] based strictly on [Record Fields]?\n"
        "End with <answer>TRUE</answer> or <answer>FALSE</answer>."
    )


def build_join_prompt(q: dict, left_row: dict | pd.Series, right_row: dict | pd.Series) -> str:
    raw = q["filter"]
    l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
    cond = PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", raw)
    l_blocks = [f"### {l_alias}.{c} ({COLUMN_LABELS.get(c, c)})\n{render_field_value(c, left_row[c])}" for c in l_cols]
    r_blocks = [f"### {r_alias}.{c} ({COLUMN_LABELS.get(c, c)})\n{render_field_value(c, right_row[c])}" for c in r_cols]
    return (
        f"[Condition]\n{cond}\n\n"
        f"[Left Record ({l_alias})]\n" + "\n\n".join(l_blocks) + "\n\n"
        f"[Right Record ({r_alias})]\n" + "\n\n".join(r_blocks) + "\n\n"
        "[Task]\nDoes the (Left, Right) record pair satisfy [Condition] based strictly on the fields above?\n"
        "End with <answer>TRUE</answer> or <answer>FALSE</answer>."
    )


def parse_verdict(text: str | None) -> int | None:
    if not text:
        return None
    matches = ANSWER_TAG_RE.findall(text)
    if matches:
        return 1 if matches[-1].upper() == "TRUE" else 0
    return None

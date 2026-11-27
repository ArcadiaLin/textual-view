"""Unit and regression tests for E2 SemCEB oracle labeling pipeline."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(EXP_DIR))

from scripts.build_dataset import (  # noqa: E402
    build_semceb_positive_df,
    make_semceb_cache_key,
    validate_query_records,
)
from scripts.run_labeling import load_done_keys, run_filter_query  # noqa: E402
from src.data_slices import load_pure_text_queries  # noqa: E402
from src.llm_client import EndpointWorker, LLMConfig  # noqa: E402
from src.prompts import (  # noqa: E402
    build_filter_prompt,
    build_join_prompt,
    extract_filter_columns,
    extract_join_columns,
    parse_verdict,
    render_field_value,
)
from src.provenance import (  # noqa: E402
    freeze_or_verify_run_manifest,
    read_jsonl_records,
    repair_jsonl_append_boundary,
)


class TestE2Core(unittest.TestCase):
    def test_render_field_value_json_lossless(self) -> None:
        self.assertEqual(render_field_value("product_title", None), "(empty)")
        self.assertEqual(render_field_value("features_json", '["A", "B"]'), "- A\n- B")
        self.assertEqual(render_field_value("description_json", '["Line 1", "Line 2"]'), "Line 1\nLine 2")
        details = '{"Brand": "X", "Best Sellers Rank": {"Cat": 12}}'
        rendered = render_field_value("details_json", details)
        self.assertIn("- Brand: X", rendered)
        self.assertIn("  - Cat: 12", rendered)

    def test_parse_verdict(self) -> None:
        self.assertEqual(parse_verdict("Reasoning...\n<answer>TRUE</answer>"), 1)
        self.assertEqual(parse_verdict("<answer> false </answer>"), 0)
        self.assertEqual(parse_verdict("<answer>TRUE</answer> wait no <answer>FALSE</answer>"), 0)
        self.assertIsNone(parse_verdict("TRUE without tags"))
        self.assertIsNone(parse_verdict(""))

    def test_all_89_queries_prompt_building(self) -> None:
        q_path = REPO_ROOT / "references/repos/SemCEB/benchmark_queries/queries.jsonl"
        queries = load_pure_text_queries(q_path)
        self.assertEqual(len(queries), 89)

        dummy_prod = pd.Series(
            {
                "doc_id": "prod_0000_X",
                "parent_asin": "X",
                "product_title": "Sample Product",
                "subtitle": "Sub",
                "author": "Alice",
                "features_json": '["Feat 1"]',
                "description_json": '["Desc 1"]',
                "details_json": '{"Brand": "Acme"}',
            }
        )
        dummy_rev = pd.Series(
            {
                "doc_id": "rev_0000001_X",
                "asin": "X",
                "parent_asin": "PX",
                "user_id": "U123",
                "timestamp_ms": 1700000000000,
                "rating": 5.0,
                "verified_purchase": True,
                "helpful_vote": 2,
                "review_title": "Great",
                "review_text": "Works well.",
            }
        )

        for q in queries:
            if q["op"] == "filter":
                cols = extract_filter_columns(q)
                self.assertTrue(len(cols) >= 1)
                row = dummy_prod if "products" in q["left_table"] else dummy_rev
                prompt = build_filter_prompt(q, row)
                self.assertIn("[Condition]", prompt)
                self.assertIn("[Record Fields]", prompt)
                self.assertNotIn("{", prompt.split("[Record Fields]")[0])
            else:
                l_alias, l_cols, r_alias, r_cols = extract_join_columns(q)
                self.assertTrue(l_cols and r_cols)
                l_row = dummy_prod if "products" in q["left_table"] else dummy_rev
                r_row = dummy_prod if "products" in q["right_table"] else dummy_rev
                prompt = build_join_prompt(q, l_row, r_row)
                self.assertIn(f"[Left Record ({l_alias})]", prompt)
                self.assertIn(f"[Right Record ({r_alias})]", prompt)
                self.assertNotIn("{", prompt.split("[Left Record")[0])

    # --- P1-1: Resume rejects mismatched model / prompt / fingerprint ---
    def test_p1_1_resume_rejects_mismatched_config_or_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td)
            data_manifest = {
                "queries_file": {"sha256": "aaa"},
                "slices": {"products_sf1000": {"sha256": "bbb"}},
            }
            cfg1 = {
                "experiment": "e02",
                "seed": 42,
                "prompt_version": "e2_v1_4rules",
                "llm": {
                    "model": "qwen3.8-27b",
                    "temperature": 0.0,
                    "max_tokens": 1024,
                    "enable_thinking": True,
                    "repair_on_truncation": True,
                    "repair_max_tokens": 16,
                    "repair_reasoning_tail_chars": 600,
                },
            }
            fp1, _ = freeze_or_verify_run_manifest(raw_dir, cfg1, data_manifest, allow_create=True)
            # Same config verifies cleanly
            fp1_again, _ = freeze_or_verify_run_manifest(raw_dir, cfg1, data_manifest, allow_create=True)
            self.assertEqual(fp1, fp1_again)

            # Changing model must raise RuntimeError
            cfg2 = json.loads(json.dumps(cfg1))
            cfg2["llm"]["model"] = "other-model"
            with self.assertRaises(RuntimeError):
                freeze_or_verify_run_manifest(raw_dir, cfg2, data_manifest, allow_create=True)

            # Existing JSONL record with old fingerprint must also be rejected by load_done_keys
            qfile = raw_dir / "Q010.jsonl"
            qfile.write_text(
                json.dumps(
                    {
                        "query_id": 10,
                        "slice": "filter_products",
                        "left_doc_id": "p1",
                        "right_doc_id": "",
                        "verdict": 1,
                        "model": "qwen3.8-27b",
                        "prompt_version": "e2_v1_4rules",
                        "run_fingerprint": "old_fp",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                load_done_keys(
                    qfile,
                    expected_query_id=10,
                    expected_slice="filter_products",
                    expected_fingerprint=fp1,
                    expected_model="qwen3.8-27b",
                    expected_prompt_version="e2_v1_4rules",
                )

    # --- P1-2: Build validates exact key set and metadata ---
    def test_p1_2_build_rejects_wrong_query_and_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qfile = Path(td) / "Q001.jsonl"
            # Write 2 bogus records with query_id=99 and non-existent keys (matches count=2!)
            qfile.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "query_id": 99,
                                "slice": "filter_products",
                                "left_doc_id": "fake_1",
                                "right_doc_id": "",
                                "verdict": 1,
                                "model": "qwen3.8-27b",
                                "prompt_version": "e2_v1_4rules",
                                "run_fingerprint": "fp_ok",
                            }
                        ),
                        json.dumps(
                            {
                                "query_id": 99,
                                "slice": "filter_products",
                                "left_doc_id": "fake_2",
                                "right_doc_id": "",
                                "verdict": 0,
                                "model": "qwen3.8-27b",
                                "prompt_version": "e2_v1_4rules",
                                "run_fingerprint": "fp_ok",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            q = {"id": 1, "slice": "filter_products", "op": "filter"}
            res = validate_query_records(
                q,
                qfile,
                expected_keys={("real_1", ""), ("real_2", "")},
                expected_fingerprint="fp_ok",
                expected_model="qwen3.8-27b",
                expected_prompt_version="e2_v1_4rules",
            )
            self.assertFalse(res["complete"])
            self.assertEqual(res["labeled"], 0)
            self.assertEqual(res["missing"], 2)
            self.assertEqual(res["invalid_count"], 2)

    # --- P1-3: Corrupted trailing fragment without newline ---
    def test_p1_3_corrupted_tail_without_newline_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qfile = Path(td) / "Q010.jsonl"
            ev_file = Path(td) / "corrupted_evidence.jsonl"
            good_line = json.dumps(
                {
                    "query_id": 10,
                    "slice": "filter_products",
                    "left_doc_id": "p1",
                    "right_doc_id": "",
                    "verdict": 1,
                    "model": "qwen3.8-27b",
                    "prompt_version": "e2_v1_4rules",
                    "run_fingerprint": "fp1",
                }
            )
            # Simulate crash mid-write: truncated tail with NO trailing newline
            qfile.write_bytes((good_line + '\n{"query_id": 10, "left_doc_id": "p2"').encode("utf-8"))

            corrupted = repair_jsonl_append_boundary(qfile, ev_file)
            self.assertEqual(len(corrupted), 1)
            self.assertTrue(corrupted[0]["missing_trailing_newline"])
            self.assertTrue(ev_file.exists())
            self.assertTrue(qfile.read_bytes().endswith(b"\n"))

            # Appending a new valid record must NOT concatenate onto the fragment
            new_line = json.dumps(
                {
                    "query_id": 10,
                    "slice": "filter_products",
                    "left_doc_id": "p2",
                    "right_doc_id": "",
                    "verdict": 0,
                    "model": "qwen3.8-27b",
                    "prompt_version": "e2_v1_4rules",
                    "run_fingerprint": "fp1",
                }
            )
            with qfile.open("a", encoding="utf-8") as fh:
                fh.write(new_line + "\n")

            valid, bad = read_jsonl_records(qfile)
            self.assertEqual(len(valid), 2)
            self.assertEqual(len(bad), 1)
            done = load_done_keys(
                qfile,
                expected_query_id=10,
                expected_slice="filter_products",
                expected_fingerprint="fp1",
                expected_model="qwen3.8-27b",
                expected_prompt_version="e2_v1_4rules",
            )
            self.assertEqual(done, {("p1", ""), ("p2", "")})

    # --- P2-4: Stop event halts queued requests ---
    def test_p2_4_stop_event_halts_queued_filter_requests(self) -> None:
        async def _run() -> int:
            with tempfile.TemporaryDirectory() as td:
                out_path = Path(td) / "Q010.jsonl"
                ev_path = Path(td) / "corrupted_evidence.jsonl"
                df = pd.DataFrame(
                    {
                        "doc_id": [f"prod_{i:04d}_A" for i in range(12)],
                        "details_json": ['{"Brand": "X"}'] * 12,
                    }
                )
                q = {
                    "id": 10,
                    "slice": "filter_products",
                    "op": "filter",
                    "filter": "Check {details_json}",
                }
                stop_event = asyncio.Event()
                cfg = LLMConfig(model="qwen3.8-27b")
                worker = EndpointWorker("http://localhost:30000", concurrency=1, cfg=cfg)
                call_count = 0

                async def fake_post(payload: dict) -> dict:
                    nonlocal call_count
                    call_count += 1
                    if call_count >= 3:
                        stop_event.set()
                    return {
                        "choices": [{"message": {"content": "<answer>TRUE</answer>", "reasoning_content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 2}},
                    }

                worker._post_chat = fake_post  # type: ignore[method-assign]
                try:
                    await run_filter_query(
                        q, df, out_path, ev_path, [worker], "qwen3.8-27b", "e2_v1_4rules", "fp1", None, stop_event
                    )
                finally:
                    await worker.aclose()
                return call_count

        executed = asyncio.run(_run())
        self.assertEqual(executed, 3)

    # --- P2-5 & P2-6: Repair token accounting + full audit trail ---
    def test_p2_5_and_6_repair_token_accounting_and_full_audit(self) -> None:
        async def _run():
            cfg = LLMConfig(model="qwen3.8-27b", repair_on_truncation=True)
            worker = EndpointWorker("http://localhost:30000", concurrency=1, cfg=cfg)
            responses = [
                {
                    "choices": [
                        {
                            "message": {"content": "partial without tag", "reasoning_content": "long thinking chain..."},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 2}},
                },
                {
                    "choices": [
                        {
                            "message": {"content": "<answer>TRUE</answer>", "reasoning_content": ""},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 5}},
                },
            ]
            idx = 0

            async def fake_post(payload: dict) -> dict:
                nonlocal idx
                r = responses[idx]
                idx += 1
                return r

            worker._post_chat = fake_post  # type: ignore[method-assign]
            try:
                return await worker.judge("sys", "user")
            finally:
                await worker.aclose()

        res = asyncio.run(_run())
        assert res is not None
        self.assertEqual(res.verdict, 1)
        self.assertIsNone(res.initial_verdict)
        self.assertTrue(res.repaired)
        # Total usage must sum BOTH initial (7/2/4) and repair (11/5/3) -> 18/7/7
        self.assertEqual((res.prompt_tokens, res.cached_tokens, res.completion_tokens), (18, 7, 7))
        # Full audit trail preserves both calls intact
        self.assertEqual(len(res.calls), 2)
        self.assertEqual(res.calls[0].call_type, "initial")
        self.assertEqual(res.calls[0].content, "partial without tag")
        self.assertEqual(res.calls[0].reasoning_content, "long thinking chain...")
        self.assertEqual(res.calls[1].call_type, "repair")
        self.assertEqual(res.calls[1].content, "<answer>TRUE</answer>")

    # --- SemCEB official compatibility export ---
    def test_semceb_compat_export_columns_and_cache(self) -> None:
        tables = {
            "products_sf100": pd.DataFrame({"doc_id": ["prod_0000_P1"], "parent_asin": ["P1"]}),
            "reviews_sf100_strat100": pd.DataFrame(
                {
                    "doc_id": ["rev_0000001_A1"],
                    "asin": ["A1"],
                    "user_id": ["U1"],
                    "parent_asin": ["P1"],
                    "timestamp_ms": [123456789],
                }
            ),
        }
        q_join = {
            "id": 65,
            "op": "join",
            "slice": "join_products_reviews",
            "left_table": "products_sf100",
            "right_table": "reviews_sf100_strat100",
            "datasets": [
                "amazon-reviews/products_filtered_with_embeddings as p",
                "amazon-reviews/reviews_filtered_with_embeddings as r",
            ],
            "filter": "Check {p.description_json} and {r.review_text}",
        }
        df = build_semceb_positive_df(q_join, [("prod_0000_P1", "rev_0000001_A1")], tables)
        self.assertEqual(
            list(df.columns),
            ["p.parent_asin", "r.asin", "r.user_id", "r.parent_asin", "r.timestamp_ms"],
        )
        self.assertEqual(len(df), 1)
        ckey = make_semceb_cache_key(q_join, "qwen3.8-27b", "100_strat100")
        self.assertIn("model_name='qwen3.8-27b'", ckey)
        self.assertIn("p:amazon-reviews/products_filtered_with_embeddings", ckey)


if __name__ == "__main__":
    unittest.main()

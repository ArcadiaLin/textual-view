import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cost_lab import AuditedClient


class AccountingTests(unittest.TestCase):
    def test_live_repeat_and_result_cache_have_separate_cost_ledgers(self):
        payload = {"model": "test", "input": "record", "questions": {"a": {"type": "noul"}}}
        body = {"answers": {"a": {"noul": .9}}, "usage": {"total_input_tokens": 100, "total_output_tokens": 0}}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"X-goog-api-key": "test-only", "GEMINI_PROXY": ""}):
            root = Path(tmp)
            client = AuditedClient(root / "trace.jsonl", root / "cache", max_attempts=2)
            def response(*args, **kwargs):
                return io.BytesIO(json.dumps(body).encode())
            with patch.object(client.opener, "open", side_effect=response) as opener:
                first = client.call(payload, {"plan_id": 0})
                replay = client.call(payload, {"plan_id": 1}, replay=True)
                repeated = client.call(payload, {"plan_id": 2})
                self.assertEqual(opener.call_count, 2)
                self.assertEqual([first["reported_input_tokens"], replay["reported_input_tokens"], repeated["reported_input_tokens"]], [100, 0, 100])
                self.assertEqual(client.attempts, 2)
                self.assertEqual(len((root / "attempts.jsonl").read_text().splitlines()), 2)
                with self.assertRaises(RuntimeError):
                    client.call(payload, {"plan_id": 3})

    def test_structurally_invalid_response_is_logged_but_never_cached(self):
        payload = {"model": "test", "input": "record", "questions": {"a": {"type": "noul"}}}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"X-goog-api-key": "test-only", "GEMINI_PROXY": ""}):
            root = Path(tmp)
            client = AuditedClient(root / "trace.jsonl", root / "cache", max_attempts=1)
            with patch.object(client.opener, "open", return_value=io.BytesIO(b'{"answers": {}}')):
                record = client.call(payload, {"plan_id": 0})
            self.assertEqual(record["http_attempts"], 1)
            self.assertIn("error_type", record)
            self.assertEqual(list((root / "cache").iterdir()), [])


if __name__ == "__main__":
    unittest.main()

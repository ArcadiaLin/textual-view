"""Unit tests for clean JSON rendering and thinking-mode prompt/parser in run_scoped_llm_judge."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_scoped_llm_judge as judge


class ScopedJudgeThinkTests(unittest.TestCase):
    def test_render_field_value_clean_json(self):
        self.assertEqual(
            judge.render_field_value("features_json", '["Point A", "Point B"]'),
            "- Point A\n- Point B",
        )
        self.assertEqual(
            judge.render_field_value("description_json", '["Para 1", "Para 2"]'),
            "Para 1\nPara 2",
        )
        rendered_details = judge.render_field_value(
            "details_json",
            '{"Item Weight":"1.4 Pounds","Best Sellers Rank":{"Arts, Crafts & Sewing":220846,"Artists Light Boxes":275}}',
        )
        self.assertIn("- Item Weight: 1.4 Pounds", rendered_details)
        self.assertIn("- Best Sellers Rank:\n  - Arts, Crafts & Sewing: 220846\n  - Artists Light Boxes: 275", rendered_details)

    def test_extract_clean_condition_and_think_prompt(self):
        pred = "Based only on the field Features (features_json): The package weight is less than one pound."
        self.assertEqual(judge.extract_clean_condition(pred), "The package weight is less than one pound.")
        prompt = judge.format_think_prompt(
            pred,
            ["features_json"],
            {"features_json": '["Lightweight design"]', "details_json": '{"Item Weight":"5 ounces"}'},
        )
        self.assertIn("[Condition]\nThe package weight is less than one pound.", prompt)
        self.assertIn("### Features (features_json)\n- Lightweight design", prompt)
        self.assertNotIn("5 ounces", prompt)

    def test_parse_bool_tag(self):
        self.assertEqual(judge.parse_bool_tag("Reasoning... <answer>TRUE</answer>"), 1)
        self.assertEqual(judge.parse_bool_tag("Reasoning... <answer> false </answer>"), 0)
        self.assertEqual(judge.parse_bool_tag("First <answer>TRUE</answer> actually <answer>FALSE</answer>"), 0)
        self.assertIsNone(judge.parse_bool_tag("Yes, it is true."))


if __name__ == "__main__":
    unittest.main()

import itertools
import random
import unittest

from cost_lab import joint_marginals, parse_answers, partition_dp, usage_fields


class EncodingTests(unittest.TestCase):
    def test_joint_encoding_recovers_all_deterministic_label_vectors(self):
        for k in range(1, 6):
            for bits in itertools.product([0, 1], repeat=k):
                probs = {"c" + "".join(map(str, other)): float(bits == other)
                         for other in itertools.product([0, 1], repeat=k)}
                self.assertEqual(joint_marginals(probs, k), list(bits))

    def test_missing_joint_config_is_rejected(self):
        with self.assertRaises(ValueError):
            joint_marginals({"c00": 1.}, 2)

    def test_invalid_responses_cannot_become_valid_cached_answers(self):
        payload = {"questions": {"a": {"type": "noul"}}}
        for response in [{"answers": {}}, {"answers": {"a": {"noul": float("nan")}}},
                         {"answers": {"a": {"noul": 1.1}}}]:
            with self.assertRaises((ValueError, KeyError)):
                parse_answers(payload, response)

    def test_unknown_usage_is_not_zero(self):
        self.assertIsNone(usage_fields({})["reported_input_tokens"])
        self.assertEqual(usage_fields({"usage": {"total_input_tokens": 0}})["reported_input_tokens"], 0)


class PlanningTests(unittest.TestCase):
    def test_dp_matches_exhaustive_search_with_risk_and_nonmonotone_costs(self):
        rng = random.Random(42)
        for _ in range(80):
            n, budget = rng.randrange(1, 8), rng.randrange(4)
            options = {i: [{"stop": j, "cost": rng.randrange(1, 30), "risk": rng.randrange(3)}
                           for j in range(i + 1, min(n, i + 4) + 1)] for i in range(n)}
            def enumerate_paths(i, risk=0, cost=0):
                if i == n:
                    return [cost] if risk <= budget else []
                return [c for a in options[i] for c in enumerate_paths(a["stop"], risk + a["risk"], cost + a["cost"])]
            costs = enumerate_paths(0)
            result = partition_dp(n, options.__getitem__, budget)
            self.assertEqual(None if result is None else result["cost"], min(costs) if costs else None)

    def test_largest_batch_can_lose(self):
        options = {0: [{"stop": 1, "cost": 3, "risk": 0}, {"stop": 2, "cost": 9, "risk": 0}],
                   1: [{"stop": 2, "cost": 3, "risk": 0}]}
        self.assertEqual(partition_dp(2, options.__getitem__)["cost"], 6)


if __name__ == "__main__":
    unittest.main()

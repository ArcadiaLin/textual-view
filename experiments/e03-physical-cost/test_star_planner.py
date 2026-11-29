import itertools
import random
import unittest

from star_planner import plan_stars


class StarTests(unittest.TestCase):
    def test_min_cut_matches_every_orientation_on_small_graphs(self):
        rng = random.Random(51)
        for _ in range(150):
            nl, nr = rng.randrange(1, 4), rng.randrange(1, 4)
            ls = {f"l{i}": rng.randrange(0, 20) for i in range(nl)}
            rs = {f"r{j}": rng.randrange(0, 20) for j in range(nr)}
            es = [{"left": i, "right": j, "left_cost": rng.randrange(0, 15), "right_cost": rng.randrange(0, 15)}
                  for i in ls for j in rs if rng.random() < .7]
            best = float("inf")
            for bits in itertools.product([0, 1], repeat=len(es)):
                left = {e["left"] for e, b in zip(es, bits) if b == 0}
                right = {e["right"] for e, b in zip(es, bits) if b == 1}
                cost = sum(ls[k] for k in left) + sum(rs[k] for k in right)
                cost += sum(e["left_cost"] if b == 0 else e["right_cost"] for e, b in zip(es, bits))
                best = min(best, cost)
            plan = plan_stars(ls, rs, es)
            self.assertAlmostEqual(plan["cost"], best)
            self.assertEqual(sorted(i for s in plan["stars"] for i in s["edges"]), list(range(len(es))))

    def test_mixing_directions_can_beat_both_uniform_directions(self):
        # Disjoint stars: each component has a different economical orientation.
        ls = {"a": 5, "b": 5, "c": 5}
        rs = {"x": 5, "y": 5, "z": 5}
        es = [{"left": l, "right": r, "left_cost": 1, "right_cost": 1}
              for l, r in [("a", "x"), ("a", "y"), ("b", "z"), ("c", "z")]]
        plan = plan_stars(ls, rs, es)
        self.assertEqual(plan["cost"], 14)
        self.assertEqual(sum(ls.values()) + len(es), 19)
        self.assertEqual(sum(rs.values()) + len(es), 19)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for E09 minimal optimizer loop (D-only isolation, math identities, LCB, budget)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from optimizer import (
    Objective,
    estimate_from_probe,
    exact_utility_from_rates,
    fit_1d_platt,
    realized_metrics,
    select_plan_budget,
    select_plan_net_utility,
    sha256_file,
    verify_and_load_d_only_parquet,
)

DIR = Path(__file__).resolve().parent
CONFIG = json.loads((DIR / "config.json").read_text())


class TestE09MinimalLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frozen_splits = json.loads(Path(CONFIG["frozen_splits_path"]).read_text())
        cls.tac_q64_tr = verify_and_load_d_only_parquet(
            CONFIG["inputs"]["tacit_9b"]["slices"]["Q064_D_train_A"]["path"],
            CONFIG["inputs"]["tacit_9b"]["slices"]["Q064_D_train_A"]["sha256"],
            "Q064",
            "D_train_A",
            cls.frozen_splits,
        )

    def test_d_only_guard_blocks_val_queries_and_v_splits(self) -> None:
        p = CONFIG["inputs"]["tacit_9b"]["slices"]["Q064_D_train_A"]["path"]
        h = CONFIG["inputs"]["tacit_9b"]["slices"]["Q064_D_train_A"]["sha256"]
        with self.assertRaises(ValueError):
            verify_and_load_d_only_parquet(p, h, "Q066", "D_cal", self.frozen_splits)
        with self.assertRaises(ValueError):
            verify_and_load_d_only_parquet(p, h, "Q064", "V_25", self.frozen_splits)
        with self.assertRaises(ValueError):
            verify_and_load_d_only_parquet(p, "0" * 64, "Q064", "D_train_A", self.frozen_splits)

    def test_all_configured_inputs_hash_match(self) -> None:
        self.assertEqual(
            sha256_file(CONFIG["frozen_splits_path"]),
            CONFIG["frozen_splits_sha256"],
        )
        for model_key, mspec in CONFIG["inputs"].items():
            for skey, sspec in mspec["slices"].items():
                df = verify_and_load_d_only_parquet(
                    sspec["path"],
                    sspec["sha256"],
                    sspec["qid"],
                    sspec["split"],
                    self.frozen_splits,
                )
                self.assertEqual(len(df), 190, f"{model_key}/{skey} should have 190 pairs")

    def test_decomposed_utility_exact_identity(self) -> None:
        for obj_d in CONFIG["objectives"]:
            obj = Objective(**obj_d)
            for cand in CONFIG["candidates"]:
                m = realized_metrics(self.tac_q64_tr, cand, "prompt_tok", obj)
                u_decomp = exact_utility_from_rates(m["pi0"], m["tpr"], m["fpr"], obj)
                self.assertAlmostEqual(m["u_edge"], u_decomp, places=12)

    def test_lcb_monotonicity_and_determinism(self) -> None:
        obj = Objective("balanced", 1.0, 1.0, 1.0)
        rng1 = np.random.default_rng(42)
        est_small = estimate_from_probe(
            self.tac_q64_tr.iloc[:15],
            CONFIG["candidates"],
            "prompt_tok",
            obj,
            n_target_pairs=190,
            probe_cost_charged=0.0,
            rng=rng1,
            mc_samples=2000,
            lcb_alpha=0.10,
        )
        rng2 = np.random.default_rng(42)
        est_small_rep = estimate_from_probe(
            self.tac_q64_tr.iloc[:15],
            CONFIG["candidates"],
            "prompt_tok",
            obj,
            n_target_pairs=190,
            probe_cost_charged=0.0,
            rng=rng2,
            mc_samples=2000,
            lcb_alpha=0.10,
        )
        rng3 = np.random.default_rng(42)
        est_large = estimate_from_probe(
            self.tac_q64_tr,
            CONFIG["candidates"],
            "prompt_tok",
            obj,
            n_target_pairs=190,
            probe_cost_charged=0.0,
            rng=rng3,
            mc_samples=2000,
            lcb_alpha=0.10,
        )
        for c in CONFIG["candidates"]:
            self.assertEqual(est_small[c].u_lcb, est_small_rep[c].u_lcb)
            self.assertLessEqual(est_small[c].u_lcb, est_small[c].u_ucb)
            w_small = est_small[c].u_ucb - est_small[c].u_lcb
            w_large = est_large[c].u_ucb - est_large[c].u_lcb
            self.assertLess(w_large, w_small)

    def test_budget_constraint_and_probe_cost_accounting(self) -> None:
        obj = Objective("balanced", 1.0, 1.0, 1.0)
        rng = np.random.default_rng(123)
        probe_df = self.tac_q64_tr.iloc[:20]
        probe_cost = float(
            probe_df["b0_prompt_tok"].sum()
            + probe_df["s2b_prompt_tok"].sum()
            + probe_df["j4_prompt_tok"].sum()
        )
        est = estimate_from_probe(
            probe_df,
            CONFIG["candidates"],
            "prompt_tok",
            obj,
            n_target_pairs=190,
            probe_cost_charged=probe_cost,
            rng=rng,
        )
        # Verify probe cost is strictly added
        for c in CONFIG["candidates"]:
            self.assertGreater(est[c].c_total_pred, probe_cost)
        # Tight budget that only allows J4_strict when probe_cost=0
        est_zero = estimate_from_probe(
            probe_df,
            CONFIG["candidates"],
            "prompt_tok",
            obj,
            n_target_pairs=190,
            probe_cost_charged=0.0,
            rng=np.random.default_rng(123),
        )
        b_tight = 0.85 * est_zero["B0"].c_total_pred
        sel = select_plan_budget(est_zero, b_tight, mode="lcb_safe_fallback")
        self.assertEqual(sel["selected"], "J4_strict")
        self.assertTrue(sel["pred_feasible"])
        # Impossible budget flags infeasible
        sel_inf = select_plan_budget(est, 100.0, mode="lcb_safe_fallback")
        self.assertFalse(sel_inf["pred_feasible"])
        self.assertEqual(sel_inf["selected"], "J4_strict")

    def test_net_utility_selector_returns_valid_candidate(self) -> None:
        obj = Objective("balanced", 1.0, 1.0, 1.0)
        est = estimate_from_probe(
            self.tac_q64_tr.iloc[:40],
            CONFIG["candidates"],
            "prompt_tok",
            obj,
            n_target_pairs=190,
            probe_cost_charged=0.0,
            rng=np.random.default_rng(7),
        )
        c = select_plan_net_utility(est, lam=0.30, cost_scale=est["B0"].c_total_pred)
        self.assertIn(c, CONFIG["candidates"])

    def test_platt_fit_handles_degenerate_and_normal(self) -> None:
        a_deg, b_deg = fit_1d_platt(np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0]))
        self.assertEqual((a_deg, b_deg), (1.0, 0.0))
        a_ok, b_ok = fit_1d_platt(
            np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95]), np.array([0, 0, 0, 1, 1, 1])
        )
        self.assertGreater(a_ok, 0.0)


if __name__ == "__main__":
    unittest.main()

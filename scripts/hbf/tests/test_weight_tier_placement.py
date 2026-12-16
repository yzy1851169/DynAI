"""Regression checks for the detailed-dataflow weight capacity policy."""
import os
import unittest

from weight_tier_placement import PlacementCapacityError, RankBudget, WeightBlock, place_weights


class PlacementTest(unittest.TestCase):
    def setUp(self):
        # The synthetic budgets encode the historical two-slot ledger; the
        # shipped prefetch default (nine slots) is a separate policy axis and is
        # asserted explicitly in test_staging_depth_*.
        self._depth = os.environ.get("SIMAI_STAGING_DEPTH")
        os.environ["SIMAI_STAGING_DEPTH"] = "2"
        self.blocks = tuple(WeightBlock(i, 32, i) for i in range(4))

    def tearDown(self):
        if self._depth is None:
            os.environ.pop("SIMAI_STAGING_DEPTH", None)
        else:
            os.environ["SIMAI_STAGING_DEPTH"] = self._depth

    def test_staging_depth_scales_the_buffer(self):
        # 16 x 64 B of weights against a 700 B budget forces a spill, so staging
        # is actually reserved; the depth then scales the buffer only.
        blocks = tuple(WeightBlock(i, 64, i) for i in range(16))
        os.environ["SIMAI_STAGING_DEPTH"] = "9"
        _, staging = place_weights([RankBudget(0, 0, 700, 0, blocks)], {0: 4096}, {0: None})
        self.assertEqual(staging, {0: 9 * 64})
        os.environ["SIMAI_STAGING_DEPTH"] = "2"
        _, staging2 = place_weights([RankBudget(0, 0, 700, 0, blocks)], {0: 4096}, {0: None})
        self.assertEqual(staging2, {0: 2 * 64})

    def test_all_hbm_needs_no_staging(self):
        homes, staging = place_weights([RankBudget(0, 0, 160, 32, self.blocks)],
                                       {0: 0}, {0: 0})
        self.assertEqual(set(homes.values()), {"hbm"})
        self.assertEqual(staging, {0: 0})

    def test_zero_hbf_uses_cpu_after_hbm(self):
        homes, staging = place_weights([RankBudget(0, 0, 128, 32, self.blocks)],
                                       {0: 0}, {0: None})
        self.assertEqual(list(homes.values()), ["hbm", "cpu", "cpu", "cpu"])
        self.assertEqual(staging, {0: 64})

    def test_node_hbf_budget_is_shared_and_exact_fit_is_legal(self):
        ranks = [RankBudget(i, 0, 96, 0, self.blocks) for i in (0, 1)]
        homes, staging = place_weights(ranks[::-1], {0: 64}, {0: 128}, shared_staging=True)
        self.assertEqual([homes[i, 1] for i in (0, 1)], ["hbf", "hbf"])
        self.assertEqual([homes[i, 2] for i in (0, 1)], ["cpu", "cpu"])
        self.assertEqual(len(homes), 8)
        self.assertEqual(staging, {0: 64, 1: 64})
        with self.assertRaisesRegex(PlacementCapacityError, "CPU weight capacity"):
            place_weights(ranks, {0: 64}, {0: 127})

    def test_hbm_rejects_missing_staging_capacity(self):
        with self.assertRaisesRegex(PlacementCapacityError, "HBM cannot hold"):
            place_weights([RankBudget(0, 0, 63, 0, self.blocks)], {0: 128}, {0: None})

    def test_weight_cap_bytes_forces_spill_and_staging(self):
        # Usable HBM is 256, total weights 128, but cap weights at 64 -> 2 blocks in HBM, 2 in HBF
        homes, staging = place_weights(
            [RankBudget(0, 0, 256, 0, self.blocks, weight_cap_bytes=64)],
            {0: 128}, {0: None})
        self.assertEqual(list(homes.values()), ["hbm", "hbm", "hbf", "hbf"])
        self.assertEqual(staging, {0: 64})

    def test_weight_cap_exceeding_usable_hbm_raises(self):
        with self.assertRaisesRegex(PlacementCapacityError, "exceeds usable HBM"):
            place_weights(
                [RankBudget(0, 0, 128, 32, self.blocks, weight_cap_bytes=100)],
                {0: 128}, {0: None})


if __name__ == "__main__":
    unittest.main()

"""Physical cut criteria and runtime guards on small synthetic examples."""

from unittest import TestCase

import dense_three_depth as f
import dense_three_depth_trial as t


class DepthTests(TestCase):
    def test_all_interactions_and_tool_states(self):
        import numpy as np

        rng = np.random.default_rng(612)
        x = rng.normal(size=(19, 10, 7))
        index = np.arange(16).reshape(-1, 4)
        grams = f.gram(x, index, (1, 2, 3, 4))
        self.assertEqual(grams.shape, (5, 4, 4))
        np.testing.assert_allclose(grams.sum(axis=(1, 2)), 1)

        # Telescoping the actual residuals is independent of the layer loop.
        def projections(start, end):
            d = x[:, 2 * end + 1] - x[:, 2 * start - 1]
            numbers = f.c.m.capture.components(d[index])
            return np.array(
                [np.sum(numbers[:, k] ** 2) for k in range(4)] + [np.sum(d[16:] ** 2)]
            )

        np.testing.assert_allclose(
            grams[:, 1:3, 1:3].sum(axis=(1, 2)), projections(2, 3) / projections(1, 4)
        )
        self.assertRaises(ValueError, f.gram, x, index * 0, (1, 2))

    def test_canceling_writes_and_equal_cost(self):
        import numpy as np

        v = np.array([2.0, -1.99, 1.0, 9.0])
        matrices = np.stack([np.outer(v, v)] * 5)
        costs = {1: (32, 10), 2: (32, 10), 3: (32, 10), 4: (10, 15)}
        a, b = f.choose(matrices, costs, 2, (1, 2, 3, 4))
        self.assertEqual(a["drop"], [1, 2])
        self.assertEqual(b["drop"], [1, 3])
        self.assertLess(max(a["ratios"]), 0.0002)
        self.assertRaises(
            ValueError, f.choose, matrices, {k: (2**k,) for k in costs}, 2, (1, 2, 3, 4)
        )

    def test_worst_training_group_controls_selection(self):
        import numpy as np

        matrices = np.stack(
            [np.diag([1.0, 5.0, 10.0])] * 4 + [np.diag([8.0, 2.0, 20.0])]
        )
        a, b = f.choose(matrices, {k: (1, 1) for k in range(3)}, 1, (0, 1, 2))
        self.assertEqual((a["drop"], b["drop"]), ([1], [2]))

    def test_decoder_keeps_the_signal_and_moves_only_the_output_site(self):
        for count in f.COUNTS:
            code = t.program(count)
            self.assertIn("ffn_swiglu-13", code)
            self.assertIn(f"l_out-{25 - count}", code)
            self.assertIn(f"llama_model_n_layer(model) == {26 - count}", code)
            self.assertNotIn("l_out-25", code)
        self.assertRaises(ValueError, t.program, 11)
        self.assertRaises(ValueError, t.deployment, "other")
        self.assertRaises(ValueError, f.plan, None, [13, 14])

    def test_evidence_stage_is_isolated_and_uses_renumbered_blocks(self):
        import dense_three_depth_tools as tools

        for n in f.COUNTS:
            self.assertIn(f"l_out-{25 - n}", tools.source(n))
            self.assertIn("llama_tokenize(", tools.source(n))
        stage = tools.stage()
        self.assertEqual(stage.ORDER, tools.ORDER)
        self.assertEqual(stage.b.PAD, t.ORIGINAL)
        self.assertNotEqual(stage.ROOT, tools.original.ROOT)
        self.assertNotEqual(stage.b.PAD, tools.original.b.PAD)
        self.assertIs(stage.Engine, tools.Engine)
        self.assertIs(stage.b.adapter, tools.adapter)
        self.assertRaises(ValueError, tools.source, 1)

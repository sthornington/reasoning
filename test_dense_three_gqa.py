"""Attention group costs, byte layout and deployment guards."""

from unittest import TestCase

import dense_three_gqa as g
import dense_three_gqa_trial as trial


class GroupTests(TestCase):
    def test_measure_direct_sums_including_cross_terms(self):
        import numpy as np

        x = np.random.default_rng(82).normal(size=(19, g.G, 6))
        idx = np.arange(12).reshape(-1, 4)[:, ::-1]
        grams = g.moments(x, idx, 4)

        def energy(x):
            z = x.sum(axis=1)
            c = g.depth.c.m.capture.components(z[idx])
            return np.array(
                [
                    *(np.sum(c[:, k] ** 2) for k in range(4)),
                    np.sum(z[12:16] ** 2),
                    np.sum(z[16:] ** 2),
                ]
            )

        np.testing.assert_allclose(
            grams[:, :4, :4].sum(axis=(1, 2)), energy(x[:, :4]) / energy(x)
        )
        self.assertRaises(ValueError, g.moments, x, idx * 0, 4)
        self.assertRaises(ValueError, g.moments, x, idx, 7)
        self.assertRaises(ValueError, g.moments, x * 0, idx, 4)

    def test_omitted_groups_can_cancel(self):
        import numpy as np

        v = np.array([1010.0, -1009.0, 2.0, 3.0, 20.0, 30.0, 40.0, 50.0])
        m = np.stack([np.outer(v, v) / v.sum() ** 2] * 6)
        r = g.choose(m)
        self.assertEqual(r["keep"], [4, 5, 6, 7])
        self.assertAlmostEqual(max(r[g.SELECTED]), (6 / v.sum()) ** 2)
        self.assertEqual(g.plan_for([r] * g.D, g.OPPOSITE), [[0, 1, 2, 3]] * g.D)
        self.assertRaises(
            ValueError, g.plan_for, [{**r, "keep": [0, 1, 1, 2]}] * g.D, g.SELECTED
        )

    def test_one_large_contrast_decides(self):
        import numpy as np

        a = np.stack([np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 15.0])] * 6)
        a[-1, 0, 0] = 20.0
        self.assertEqual(g.choose(a)["keep"], [0, 5, 6, 7])

    def test_heads_follow_corresponding_key_value_and_output_blocks(self):
        import numpy as np

        ids = [0, 3, 5, 7]
        for key, n in (("attn_q", 512), ("attn_k", 128), ("attn_v", 128)):
            data = np.arange(8 * n * 9, dtype="u1").reshape(8 * n, 9)
            expected = np.concatenate([data[i * n : (i + 1) * n] for i in ids])
            np.testing.assert_array_equal(
                g.select(data, key, ids).ravel(), expected.ravel()
            )
        packed = np.arange(g.W * 2304, dtype="u1").reshape(g.W, 2304)
        expected = np.concatenate(
            [packed[:, i * 288 : (i + 1) * 288] for i in ids], axis=1
        )
        np.testing.assert_array_equal(
            g.select(packed, "attn_output", ids).reshape(g.W, -1), expected
        )
        self.assertRaises(ValueError, g.select, packed, "attn_output", [0, 2, 4, 4])
        self.assertEqual(g.SAVED, 273940480)
        self.assertEqual(870546524 - g.SMALLER, 712737884)

    def test_guards_on_decoding_and_trace(self):
        p = g.tr.program()
        self.assertEqual(p.count('"kqv_out-'), 19)
        self.assertIn("bridge.depth==19", p)
        self.assertIn("(state.length-1)*sizeof(data_out)", p)
        text = """n_head = 16
n_head_kv = 4
CUDA0 KV buffer size =    19.00 MiB
CUDA0 model buffer size = 660.00 MiB
CUDA0 LoRA buffer size = 1.00 MiB
CUDA0 compute buffer size = 100.00 MiB
CUDA_Host output buffer size = 1.00 MiB
CUDA_Host compute buffer size = 5.00 MiB
CPU_Mapped model buffer size = 150.00 MiB"""
        self.assertEqual(trial.memory(g.SELECTED, text), (19.0, 780.0, 936.0))
        self.assertRaises(ValueError, trial.memory, g.BASE, text)
        self.assertRaises(
            ValueError, trial.memory, g.OPPOSITE, text.replace("19.00", "38.00")
        )

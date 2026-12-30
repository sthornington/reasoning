import unittest

import dense_count_report as result
from skills_probe import digest

c = result.c
fit = result.fit
trial = result.trial


class CountSwap(unittest.TestCase):
    def test_layout_and_sign(self):
        wrong = list(c.TWOS[:3])
        design = list(c.design([8, 15], wrong))
        self.assertEqual(len(design), 86)
        self.assertEqual(len(set(design)), 86)

        def output(i):
            return [
                12,
                0,
                [
                    0,
                    0,
                    0,
                    1,
                    1 + int(i in c.TWOS) + int(i in c.TWOS and i not in wrong),
                ],
            ]

        rows = [output(i) for i in range(16)] + [output(j) for _, j, l in design]
        self.assertEqual(
            c.metrics(rows, [8, 15], wrong)["8"], {"order": 1.0, "number": 1.5}
        )
        rows[16] = output(c.TWOS[-1])
        with self.assertRaisesRegex(ValueError, "Identity mismatch"):
            c.metrics(rows, [8, 15], wrong)

    def test_protected(self):
        import numpy as np

        rng = np.random.default_rng(25)
        h = rng.normal(size=(16, 80))
        guards = rng.normal(size=(20, 80))
        wrong = list(c.TWOS[:3])
        v, d = fit.protected(h, guards, wrong)
        np.testing.assert_allclose(guards @ v, 0.0, atol=1e-9)
        np.testing.assert_allclose(h @ v, np.isin(np.arange(16), wrong), atol=1e-9)
        np.testing.assert_allclose(
            d + h[wrong].mean(axis=0), h[list(c.TWOS[3:])].mean(axis=0)
        )
        with self.assertRaises(ValueError):
            fit.protected(h, guards, [0, 1, 2])

    def test_export(self):
        import numpy as np

        left = np.ones((1, 4), dtype="<f2")
        right = np.arange(3, dtype="<f2").reshape(-1, 1)
        x = "blk.25.ffn_down.weight.lora_"
        y = np.array([0.5, 1.0, -0.25, 0.25])
        b = np.array([-1.0, 0.5, 1.0])
        mat = fit.merged({x + "a": left, x + "b": right}, 25, y, b)
        np.testing.assert_allclose(
            4.0 * mat[x + "b"] @ mat[x + "a"], 8.0 * right @ left + np.outer(b, y)
        )

    def test_constant(self):
        raw = [[23, 1, [0, 0, 0, 2, 1 if i in c.TWOS else -1, 0, 0]] for i in range(16)]
        self.assertEqual(fit.bonus(raw), 2.0)
        raw[0][-1][4] = 5
        with self.assertRaises(ValueError):
            fit.bonus(raw)

    def test_no_reference_in_decisions(self):
        def engine(stage, prompts):
            self.assertEqual(stage, "count")
            self.assertTrue(all(isinstance(p, str) for p in prompts))
            return {
                "rows": [[10, 1, [0, 0, 0, 1, 0.9, 0, 0]] for _ in prompts],
                "seconds": 1,
                "prompts": digest(prompts),
            }

        self.assertEqual(trial.evaluate("counts", engine, 0.0), [1] * 160)
        self.assertEqual(trial.evaluate("counts", engine, 0.2), [2] * 160)
        hits, groups = result.comparison([y for _, _, y in trial.examples()])
        self.assertEqual((len(hits), groups), (144, [16, 16, 16, 16, 96]))

    def test_stack(self):
        import numpy as np

        x = "blk.7.ffn_down.weight.lora_"

        def matrices(rank):
            return {
                x + "a": np.ones((rank, 8448), dtype="f2"),
                x + "b": np.ones((3072, rank), dtype="f2"),
            }

        plain = matrices(4)
        extra = matrices(1)
        out = result.deploy.stack(plain, extra, set(plain))
        self.assertEqual(out[x + "a"].shape, (8, 8448))
        self.assertEqual(out[x + "b"].shape, (3072, 8))
        self.assertEqual(out[x + "b"][0, :] @ out[x + "a"][:, 0], 16.0)
        with self.assertRaises(ValueError):
            result.deploy.stack(plain, {x + "b": extra[x + "b"]}, set(plain))

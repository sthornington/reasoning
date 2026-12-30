import unittest

import dense_bridge_report as review

t = review.trial
fit = t.fit


class TransferChecks(unittest.TestCase):
    def test_protected_regression(self):
        import numpy as np

        rng = np.random.default_rng(972)
        x = rng.normal(size=(13, 32))
        guard = rng.normal(size=(4, 32))
        q = np.linalg.qr(guard.T)[0]
        y = rng.normal(size=(13, 4))
        v = fit.solve(x, q, y, 0.01)
        z = x - x @ q @ q.T
        penalty = 0.01 * (z * z).sum() / len(x)
        ref = np.linalg.solve(z.T @ z + penalty * np.eye(32), z.T @ y)
        np.testing.assert_allclose(v.T, ref, atol=1e-11)
        np.testing.assert_allclose(guard @ v.T, 0, atol=1e-11)
        with self.assertRaises(ValueError):
            fit.solve(x * 0, q, y, 0.01)

    def test_repacking(self):
        import numpy as np

        h = fit.n.HIDDEN
        key = "blk.25.ffn_down.weight.lora_"
        x = np.ones((1, h), dtype=np.float16)
        y = np.ones((3072, 1), dtype=np.float16) / 8
        old = {key + "a": x, key + "b": y}
        readout = np.ones((3072, 4))
        v = np.full_like(x, 2.0)
        w = np.ones((4, h))
        for j, c in ((None, None), (v, None), (None, w), (v, w)):
            mats = fit.assemble(old, readout, j, c)
            left, right = mats[key + "a"], mats[key + "b"]
            self.assertEqual(left.shape, (8, h))
            self.assertEqual(right.shape, (3072, 8))
            product = right[:3].astype("d") @ left[:, :3]
            np.testing.assert_allclose(
                product, 1 + (2 if j is not None else 0) + (4 if c is not None else 0)
            )

    def test_adjustment(self):
        raw = [7, 0, list(range(11))]
        shifted = t.adjust(raw, [-1] * 5)
        self.assertEqual(shifted[2], [0, 1, 1, 2, 3, 4, 5, 7, 8, 9, 10])
        self.assertEqual(raw[2], list(range(11)))
        with self.assertRaises(ValueError):
            t.adjust(raw, [1] * 4)
        packet = {"prompts": t.digest(["x", "y"]), "rows": [raw, raw], "seconds": 1.0}
        self.assertEqual(t.packets("judge", ["x", "y"], packet)["y"], raw)
        with self.assertRaises(ValueError):
            t.packets("judge", ["y", "x"], packet)

    def test_choice_errors(self):
        names = tuple("ABCD")
        part = (names, 1, tuple(f"The holder is one of [{x}]." for x in names))
        votes = [int(i != j) for i in range(4) for j in range(4)]
        out = [(votes, [1] * 4, "A"), (votes, [0] * 4, "A"), (votes, [0, 0, 1, 0], "B")]
        self.assertEqual(review.stages([part] * 3, out), (3, 1, 1, 1, 1, 1))
        with self.assertRaises(ValueError):
            review.stages([part] * 2, out)


class ListedAnswers(unittest.TestCase):
    def test_format(self):
        import dense_option_replay as p

        names = ("Anne", "Amy", "Bea", "Ben")
        self.assertEqual(p.grammar(names), p.grammar(tuple(reversed(names))))
        for bad in (names[:3], (*names[:3], "Anne"), (*names[:3], 'bad"')):
            with self.assertRaises(ValueError):
                p.grammar(bad)

    def test_prefix(self):
        import dense_option_replay as p

        end = p.reserve.END
        self.assertEqual(p.branch([8, 35, 91, 2], "closed"), [8, *end])
        self.assertEqual(p.branch([8, 9, *end, 12, 2], "early"), [8, 9, *end])
        work = [8] * p.reserve.CAP
        self.assertEqual(p.branch([*work, *end, 22, 2], "limit"), work + end)
        for bad, state in (
            ([1, 2, 35], "early"),
            ([35], "limit"),
            (work + end, "closed"),
            ([91, 2], "closed"),
        ):
            with self.assertRaises(ValueError):
                p.branch(bad, state)

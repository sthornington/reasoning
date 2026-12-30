import unittest

import dense_five_report as report
import dense_whole_report as whole
from skills_probe import digest

s, t = report.s, report.trial
fit = t.fit


class CountTargets(unittest.TestCase):
    def setUp(self):
        self.names = tuple("ABCD")
        self.claims = ("a", "b", "c", "d")
        self.other = ("a", "b", "x", "d")
        self.parts = [
            (self.names, n, group)
            for n in (1, 2)
            for group in (self.claims, self.other)
        ]

    def test_matched(self):
        pairs = s.grouped(self.parts)
        self.assertEqual(len(pairs), 32)
        for i, (name, claims) in enumerate(pairs):
            self.assertEqual(pairs[i ^ 4][0], name)
            self.assertEqual(
                sum(x != y for x, y in zip(pairs[i ^ 4][1], claims, strict=True)), 1
            )
        with self.assertRaises(ValueError):
            s.grouped(self.parts[::-1][1:])
        with self.assertRaises(ValueError):
            s.grouped([self.parts[0]] * 4)

    def test_model_counts(self):
        def engine(key, ps):
            values = [3.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 4.0, 2.0, 1.0, 0.0]
            return {
                "rows": [[22, 1, values] for _ in ps],
                "prompts": digest(ps),
                "seconds": 1,
            }

        source = s.teacher(s.grouped(self.parts), engine, 1.0)
        self.assertEqual(source[0], [1.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(
            t.act(self.parts, engine, [0.0] * 5), [([1] * 4, "A", 110)] * 4
        )
        self.assertEqual(
            t.act(self.parts, engine, [0.0, 0.0, 3.0, 0.0, 0.0]),
            [([2] * 4, "A", 110)] * 4,
        )
        with self.assertRaises(ValueError):
            s.unpack(["a", "b"], engine("count", ["b", "a"]))

    def test_dual_against_primal(self):
        import numpy as np

        rng = np.random.default_rng(85)
        x = rng.normal(size=(24, 13))
        y = rng.normal(size=(24, 4))
        for pair in (0.0, 2.0):
            w = np.eye(24)
            for i in range(24):
                w[i, i] += pair
                w[i, i ^ 4] -= pair
            expected = np.linalg.solve(
                x.T @ w @ x + fit.RIDGE * np.eye(13), x.T @ w @ y
            )
            measured = x.T @ fit.dual(x @ x.T, y, pair)
            np.testing.assert_allclose(measured, expected, atol=1.0e-10)

    def test_shuffle(self):
        import numpy as np

        ids = np.arange(64)
        perm = fit.shuffle(ids)
        self.assertEqual(set(perm), set(ids))
        self.assertTrue((perm // 4 == ids // 4).all())
        self.assertFalse((perm == ids).any())
        self.assertTrue((perm[ids ^ 4] == (perm ^ 4)).all())

    def test_verified(self):
        claims = ("The holder is one of [A].",) + ("The holder is not one of [A].",) * 3
        rows = [([1, 3, 3, 3], "A", 50)] * 3 + [([1, 3, 2, 3], "A", 50)]
        scores = report.score([(self.names, 1, claims)] * 4, ["A"] * 4, rows)
        self.assertEqual(scores, (15, 3, 4, {0}, set()))


class WholeResponses(unittest.TestCase):
    def test_finished(self):
        data = [(i, "prompt", "A") for i in range(8)]
        outputs = [[i, "A", 210, True, "closed", 0.1] for i in range(8)]
        outputs[1][1] = "B"
        outputs[3][1] = ""
        outputs[3][3] = False
        left, right = whole.paired(data, outputs)
        self.assertEqual(left["complete"], {0})
        self.assertEqual(right["complete"], set())
        self.assertEqual(right["wrong"], 1)
        self.assertEqual(right["timeout"], 1)
        self.assertEqual(right["stable"], {0})
        self.assertEqual(right["flips"], set())
        with self.assertRaises(ValueError):
            whole.paired(data, list(reversed(outputs)))

    def test_rollback(self):
        trial = whole.trial
        rows = [["a", "A", 20, True, "early", 0.5]]
        cfg = {"batch": 12, "budget": 768}
        doc = {"config": cfg, "rows": rows, "digest": digest(rows)}
        trial.validate(doc, cfg, ["a"])
        before = trial.replay(rows)
        rows[0][-1] = 0.01
        self.assertEqual(before, trial.replay(rows))
        rows[0][2] = 21
        self.assertNotEqual(before, trial.replay(rows))
        with self.assertRaises(ValueError):
            trial.validate(doc, cfg, ["a"])

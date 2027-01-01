"""Selection, paired damage and calibration checks before multi-layer masking."""

from types import SimpleNamespace
from unittest import TestCase

import dense_three_early_rank as rank
import dense_three_narrow_report as report

states = rank.states


class EarlyTests(TestCase):
    def test_nested_paths(self):
        import numpy as np

        rng = np.random.default_rng(991)
        grams = []
        for n in rank.SIZES:
            x = rng.normal(size=(3, n, 30))
            grams.append(x @ x.transpose(0, 2, 1))
        paired = rank.path(grams, rank.PAIRED, 106)
        shuffled = rank.path(grams, rank.CONTROL, 106)
        self.assertNotEqual(paired, shuffled)
        for budget in rank.BUDGETS:
            self.assertEqual(
                [i for i, k in paired[:budget]], [i for i, k in shuffled[:budget]]
            )
            for arm in rank.ARMS:
                path = rank.path(grams, arm, budget)
                self.assertEqual(len(set(path)), budget)
                self.assertTrue(
                    all(
                        sum(j == i for j, _ in path) <= n // 2
                        for i, n in enumerate(rank.SIZES)
                    )
                )
        for label, path in [(rank.PAIRED, paired), (rank.CONTROL, shuffled)]:
            self.assertEqual(path[:26], rank.path(grams, label, 26))

    def test_marginal_cost(self):
        import numpy as np

        values = np.array([[1.0, 0], [0, 2], [-2.25, 0], [6.0, 0]])
        g = np.stack([values @ values.T] * 3)
        diag = rank.path([g], rank.ENERGY, 2)
        paired = rank.path([g], rank.PAIRED, 2)
        self.assertEqual(diag, [(0, 0), (0, 1)])
        self.assertEqual(paired, [(0, 0), (0, 2)])
        np.testing.assert_allclose(rank.loss([g, g], paired), [1.25 / np.sqrt(2)] * 3)
        with self.assertRaises(ValueError):
            rank.path([g], rank.PAIRED, 3)

    def test_evidence_vs_common(self):
        import numpy as np

        x = np.diag([1.0, 3.0])
        g = np.stack([x, np.diag([9.0, 0]), x])
        self.assertEqual(rank.path([g], rank.PLAIN, 1), [(0, 0)])
        self.assertEqual(rank.path([g], rank.PAIRED, 1), [(0, 1)])

    def test_partitions(self):
        import numpy as np

        train, test = rank.partitions()
        for (ix, changes, commands), n, m in ((train, 144, 64), (test, 48, 32)):
            self.assertEqual((len(ix), len(commands)), (n, m))
            self.assertEqual(changes.shape, (n // 12, n))
            np.testing.assert_allclose(changes.sum(1), 0, atol=1e-6)
        self.assertEqual(
            sorted([*train[0], *train[2], *test[0], *test[2]]), list(range(288))
        )
        self.assertEqual(sum(rank.SIZES), 266)
        self.assertEqual(states.STRIDE, 4 * (266 * 256 + 1))
        self.assertIn("bridge.observed==13", states.program())
        self.assertIn("constexpr bool gpu=false;", states.program())
        self.assertIn(states.READY, rank.job().requires)

    def test_invalid_loss_separation(self):
        q = SimpleNamespace(kind="route", code="word", answer="YES")
        data = list(
            report.outcomes(
                [q] * 4,
                [("YES", True), ("NO", True), ("YES", False), ("NOPE", True)],
                set(range(4)),
                {0, 2},
            )
        )
        self.assertEqual(data, [("route", 1, 2, 1, 1, 2, 2, 1)])

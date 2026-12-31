"""Training-only tests for isolated edits to lookup starts."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import dense_request_fit as fit

FACT, WEB = fit.TOOLS
YES, NO = fit.ac.b.n.YES, fit.ac.b.n.NO


def record(best, runner=YES):
    return [0, 0, 54, -1, best, runner, 9, 7]


class LookupTests(unittest.TestCase):
    def test_selection_excludes_correct_calls_and_wide_errors(self):
        labels = [FACT, WEB, FACT, WEB, YES, NO]
        orig = [record(v) for v in (YES, FACT, FACT, NO, FACT, WEB)]
        wide = [record(v) for v in (FACT, WEB, FACT, FACT, YES, NO)]
        self.assertEqual(fit.select(labels, orig, wide), [0, 1])
        with self.assertRaises(ValueError):
            fit.select(labels, orig, wide[1:])

    def test_fit_and_check_split(self):
        labels = [FACT] * 72 + [WEB] * 12 + [YES] * 12
        before = [YES] * 96
        before[1] = FACT
        wide = labels.copy()
        wide[2] = WEB
        sentinel = [WEB] * 96

        def source(words):
            return {
                "records": [record(v) for v in sentinel + words],
                "tokens": [YES, NO],
            }

        inputs = [([], v) for v in labels + sentinel]
        with patch.object(fit.d.CALIB, "inputs", return_value=inputs):
            _, selected_labels, indices, summary = fit.training(
                source(before), source(wide)
            )
            self.assertEqual(selected_labels, labels)
            self.assertEqual(indices, [0, *range(3, 84)])
            self.assertEqual(
                summary, {"before": [1, 0], "wide": [71, 12], "selected": [70, 12]}
            )
            bad = source(before)
            bad["records"][-1][2] += 1
            with self.assertRaises(ValueError):
                fit.training(bad, source(wide))

    def test_competitor_checks(self):
        labels = [FACT, WEB, WEB, FACT]
        rows = [record(YES, NO), record(FACT), record(WEB), record(FACT)]
        scores = [[8, 7], [10, 11], [7, 8], [7, 6]]
        self.assertEqual(fit.forecast(labels, rows, scores), [0, 2])

    def test_queue(self):
        work = list(fit.jobs())
        self.assertEqual([j.marker for j in work], [fit.marker(k) for k in fit.FILES])
        for k, j in zip(fit.FILES, work, strict=True):
            self.assertEqual(j.command[-3:], ("./run-block-cut", "--request-fit", k))
            self.assertIn(fit.joint.marker(k), j.requires)
            self.assertIn(fit.parent.stages()[0].marker(fit.parent.KEY), j.requires)
            self.assertIn(fit.d.CALIB.INPUTS, j.requires)
        with self.assertRaises(ValueError):
            fit.marker("mean-16")
        with self.assertRaises(ValueError):
            fit.path(fit.FILES[0], fit.RESET)


@unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
class ProjectionTests(unittest.TestCase):
    def test_targets_and_permutation(self):
        import numpy as np

        labels = [FACT] * 10 + [WEB] * 6
        rows = [record(YES, NO) for _ in labels]
        scores = np.tile([4.0, 5.0], (len(rows), 1))
        y = fit.targets(rows, labels, scores)
        np.testing.assert_array_equal(y, fit.targets(rows, labels, scores))
        np.testing.assert_array_equal(y[:, 0, 0], [8] * 10 + [0] * 6)
        np.testing.assert_array_equal(y[:, 0, 1], [0] * 10 + [7] * 6)
        np.testing.assert_array_equal(y[:, 1], np.tile([8, 0], (len(labels), 1)))
        self.assertFalse(np.array_equal(y[:, 2], y[:, 0]))
        np.testing.assert_array_equal(y[:, 2].sum(axis=0), y[:, 0].sum(axis=0))
        y = fit.targets([record(FACT), record(FACT)], [WEB, WEB], [[9, 2], [12, 2]])
        np.testing.assert_array_equal(y[:, 1], [[1, 0], [0, 0]])

    def test_only_unused_slots_change_and_answer_readouts_stay_fixed(self):
        import numpy as np

        rng = np.random.default_rng(917)
        a = rng.normal(size=(fit.joint.RANK, 32)).astype("<f2")
        z = rng.normal(size=(64, fit.joint.RANK)).astype("<f2")
        head = rng.normal(size=(17, 64))
        dual = np.linalg.pinv(head)[:, -2:]
        x = rng.normal(size=(16, 32))
        update = fit.joint.fit(x[2:], x[:2], rng.normal(size=(14, 2)))
        with self.assertRaises(ValueError):
            fit.append(a, z, update, dual)
        a[fit.SLOTS] = 0
        z[:, fit.SLOTS] = 0
        b, t = fit.append(a, z, update, dual)
        keep = np.ones(fit.joint.RANK, dtype=bool)
        keep[fit.SLOTS] = False
        np.testing.assert_array_equal(a[keep], b[keep])
        np.testing.assert_array_equal(z[:, keep], t[:, keep])
        delta = fit.response(x, head, b, t, fit.SLOTS)
        np.testing.assert_allclose(delta[:, :-2], 0, atol=0.005)
        np.testing.assert_allclose(delta[:, -2:], x @ update, atol=0.005)
        np.testing.assert_allclose(delta[:2], 0, atol=0.005)


if __name__ == "__main__":
    unittest.main()

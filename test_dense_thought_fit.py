import itertools
import unittest

import dense_thought_fit as f
import dense_thought_report as report
import dense_thought_trial as trial


class MatchedWork(unittest.TestCase):
    def items(self):
        import random

        rng = random.Random(341)
        return [
            q
            for i in range(8)
            for domain in f.t.c.DOMAINS
            for q in f.t.group(domain, f.t.FIT, rng, i)
        ]

    def test_keep_or_drop_whole_group(self):
        import numpy as np

        items = self.items()
        rows = [["YES", 10, True, True]] * len(items)
        rows[4] = ["", 768, False, False]
        rows[78] = ["", 40, True, True]
        keep, counts = f.mask(rows, items)
        self.assertEqual(sum(counts.values()), 30)
        self.assertEqual(np.flatnonzero(~keep).tolist(), [4, 5, 6, 7, 76, 77, 78, 79])
        with self.assertRaises(ValueError):
            f.mask([["", 768, False, False]] * len(items), items)

    def test_interventions_ignore_shared_shifts(self):
        import numpy as np

        rng = np.random.default_rng(919)
        x, y = rng.normal(size=(2, 128))
        old, response = rng.normal(size=(2, 128))

        def record(z, q, offset):
            return [
                {f.s.OPEN: z + d, f.t.CORE: z + d - q - offset} for d in (-1.0, 1.0)
            ]

        keep = np.ones(128, dtype=bool)
        keep[16:20] = False
        rows = [["YES" if i % 2 else "NO", 10, True, True] for i in range(128)]
        goals, lens = f.targets(record(x, old, 9), record(y, response, -15), rows, keep)
        for name, val in goals.items():
            self.assertAlmostEqual(float(np.sqrt(np.mean(val**2))), 3.0)
            if name in (f.POST, f.PRE, f.MIX):
                z = val.reshape(-1, 4)
                np.testing.assert_allclose(z[:, 0], -z[:, 1])
                np.testing.assert_allclose(z[:, 0], z[:, 3])
        np.testing.assert_allclose(
            goals[f.POST] * lens[f.POST] / 3,
            f.guard.f.interaction(response[keep]).ravel(),
        )
        np.testing.assert_allclose(
            np.sort(abs(goals[f.MIX])), np.sort(abs(goals[f.POST]))
        )
        self.assertNotEqual(goals[f.MIX].tolist(), goals[f.POST].tolist())
        y[~keep] += 100
        b, _ = f.targets(record(x, old, 0), record(y, response, 0), rows, keep)
        for name, val in goals.items():
            np.testing.assert_allclose(b[name], val, atol=1e-10)
        keep[16] = True
        with self.assertRaises(ValueError):
            f.targets(record(x, old, 0), record(y, response, 0), rows, keep)

    def test_projection_and_rounded_equivalence(self):
        import numpy as np

        rng = np.random.default_rng(300)
        x = rng.normal(size=(32, 96))
        active = rng.normal(size=(23, 96))
        base = rng.normal(size=32)
        goals = {k: rng.normal(size=32) for k in f.TARGETS}
        new, metrics = f.solve(x, active, base, goals)
        compare = dict(zip(f.guard.f.ARMS, f.TARGETS[:4], strict=True))
        ref = f.guard.f.solve(
            x, active, base, {old: goals[new] for old, new in compare.items()}
        )
        for k, v in compare.items():
            np.testing.assert_array_equal(new[v], ref[k][0])
            self.assertLess(metrics[v]["guard"], 1e-3)

    def test_token_constraints_after_rounding(self):
        import numpy as np

        matrix = np.random.default_rng(1953).normal(size=(15, 256))
        plain, guard = f.output(matrix, 5)
        baseline = (matrix @ plain.astype("d") * 8).ravel()
        protected = (matrix @ guard.astype("d") * 8).ravel()
        np.testing.assert_allclose(protected[:5], baseline[:5], atol=0.0001)
        self.assertLess(max(abs(protected[5:])), 0.0001)
        self.assertGreater(max(abs(baseline[5:])), 0.01)

    def test_replay_and_teacher_completion(self):
        items = self.items()
        answers = [["YES" if q.yes else "NO", 10, True, True] for q in items]
        answers[1] = ["", 768, False, False]
        answers[3] = ["", 12, True, True]
        right = report.correct(items, answers)
        self.assertEqual(len(right), 126)
        self.assertEqual(len(report.groups(right, range(128))), 31)
        rows = [[3, 1, [1.0] * 11] for _ in range(576)]
        rec = {"seconds": 1.0, "rows": rows}
        self.assertEqual(trial.validate(rec, rows, trial.RESET), rec)
        ref = [*rows]
        ref[25] = [3, 1, [0.5] * 11]
        with self.assertRaises(ValueError):
            trial.validate(rec, ref, trial.RESET)

    def test_dependency_chain(self):
        jobs = list(trial.jobs())
        self.assertEqual(len(jobs), 19)
        self.assertEqual(len({v.marker for v in jobs}), 19)
        self.assertIn(f.h.DONE, jobs[1].requires)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertIsNone(trial.adapter(trial.RESET))
        self.assertEqual(
            trial.adapter(trial.RESET, True), trial.tool.path(trial.tool.RESET)
        )

    def test_reused_indices_in_separate_panels(self):
        import dense_thought_transfer_report as y

        pairs = [
            ({0, 1}, {trial.BASE: {0}, f.POST: {1}}),
            ({0}, {trial.BASE: {0}, f.POST: {0, 1}}),
        ]
        self.assertEqual(y.together(pairs, f.POST), (3, 2, 1, 2, 1, 1))
        self.assertEqual(y.together(pairs, trial.BASE), (2, 0, 0, 2, 1, 0))

    def test_combined_gate_rejects_traded_wins(self):
        import dense_thought_transfer_report as y

        scores = {
            trial.BASE: {1},
            f.PRE: {0},
            f.MIX: {4},
            f.ANS: {5},
            f.POST: {1, 2},
            f.PROTECT: {3, 4, 5},
        }
        pair = ({1, 2, 3, 4}, scores)
        self.assertTrue(y.passes(f.POST, [pair, pair]))
        self.assertFalse(y.passes(f.PROTECT, [pair, pair]))
        self.assertFalse(y.passes(f.POST, [pair]))
        scores[f.ANS] = {5, 6}
        self.assertFalse(y.passes(f.POST, [pair, pair]))
        original = {"search": {1, 2}, "reading": {1}}
        self.assertTrue(y.retained(original, original))
        self.assertFalse(y.retained(original, {"search": {1, 3, 4}, "reading": {1}}))
        self.assertFalse(y.retained(original, {"search": {1, 2}, "reading": {2}}))

import itertools
import unittest
from unittest.mock import patch

import dense_resident_trial as t

f = t.f


class ResidentWeights(unittest.TestCase):
    def test_inactive_target_never_pulled_back(self):
        import numpy as np

        z = np.eye(5)
        base = np.array([8.0, -5.0, 0.0, 1.0, -0.2])
        target = np.array([3.0, -3.0, 3.0, -2.0, 0.0])
        w, err = f.weight(z, base, target, 1.0, True)
        np.testing.assert_allclose(w, [0.0, 0.0, 1.5, -1.5, 0.0])
        self.assertLess(err, 1e-10)
        w, _ = f.weight(z, base, target, 1.0, False)
        np.testing.assert_allclose(w, (target - base) / 2)

    def test_against_enumeration(self):
        import numpy as np

        rng = np.random.default_rng(375477)
        for _ in range(12):
            z = rng.normal(size=(6, 4))
            base, goal = rng.normal(size=(2, 6))
            reg = 0.01
            s = np.sign(goal)
            w, _ = f.weight(z, base, goal, reg, True)
            solutions = []
            for b in itertools.product((False, True), repeat=6):
                mask = np.array(b)
                zz = z[mask]
                candidate = np.linalg.solve(
                    zz.T @ zz + reg * np.eye(4), zz.T @ (goal - base)[mask]
                )
                if np.array_equal((goal - base - z @ candidate) * s > 0, mask):
                    solutions.append(candidate)
            self.assertEqual(len(solutions), 1)
            np.testing.assert_allclose(w, solutions[0], atol=1e-8)

    def test_zero_no_supervision(self):
        import numpy as np

        rng = np.random.default_rng(766)
        x, guards = rng.normal(size=(2, 8, 48))
        base = rng.normal(size=8)
        labels = {k: rng.normal(size=8) for k in (f.f.ANS, f.f.POST, f.f.MIX)}
        a = f.solve(x, guards, base, labels)
        b = f.solve(x, guards, base, {k: -y for k, y in labels.items()})
        np.testing.assert_array_equal(a[f.ZERO][0], b[f.ZERO][0])
        for k, (w, err) in a.items():
            self.assertLess(err, 1e-7)
            self.assertLess(np.max(abs(guards @ w)), 0.005)
            if k != f.ZERO:
                self.assertFalse(np.array_equal(w, b[k][0]))

    def test_shared_file_and_replay(self):
        tasks = list(t.jobs())
        self.assertEqual(len(tasks), 1 + 2 * len(f.ORDER))
        for a, b in itertools.pairwise(tasks):
            self.assertIn(a.marker, b.requires)
        for k in f.ORDER:
            self.assertIn(
                t.marker(k),
                next(a for a in tasks if a.marker == t.marker(k, True)).requires,
            )
        self.assertEqual(f.path(f.PAD), f.path(f.RESET))
        self.assertEqual(f.path(f.OLD), t.v.adapter(f.f.POST, True))
        self.assertNotEqual(f.path(f.OLD), t.v.adapter(f.f.POST, False))

    def test_reject_mismatched_adapter(self):
        doc = {"config": {"adapter": "x"}}
        other = {"config": {"adapter": "y"}}
        with (
            patch.object(t, "read", side_effect=[doc, other]),
            patch.object(t, "config", return_value={}),
            patch.object(t.tool.trial, "groups", return_value={}),
            self.assertRaisesRegex(ValueError, "Changed files"),
        ):
            t.checked(f.EFFECT)


class ResidentScreen(unittest.TestCase):
    def test_shared_teacher_success_required(self):
        import dense_resident_report as r

        scores = {
            f.PAD: {0, 1},
            f.EFFECT: {0, 1, 3},
            f.ANSWER: {0, 1},
            f.MIX: {1},
            f.ZERO: {0},
        }
        shared = {q: {"search": {0}, "reading": {1}} for q in (f.PAD, f.EFFECT)}
        pairs = [({0, 1}, scores)] * 2
        self.assertTrue(r.passes(f.EFFECT, pairs, shared))
        scores[f.EFFECT] = {0, 2, 3}
        self.assertFalse(r.passes(f.EFFECT, pairs, shared))
        scores[f.EFFECT] = {0, 1, 2, 3}
        shared[f.EFFECT]["reading"] = {2, 3}
        self.assertFalse(r.passes(f.EFFECT, pairs, shared))

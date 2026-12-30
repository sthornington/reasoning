"""Invariants for transferring a conditional change from the teacher."""

import itertools
import unittest
from types import SimpleNamespace

import dense_deduction as t
import dense_deduction_fit as fit
import dense_deduction_report as report


class ConditionalChange(unittest.TestCase):
    def test_interaction_removes_main_effects(self):
        import numpy as np

        x = np.array([[[1.0, 3.0], [2.0, 5.0], [6.0, 5.0], [7.0, 7.0]]])
        v = np.array([[2.0, -1.0]])
        np.testing.assert_array_equal(fit.interaction(x, v), [[0.0, 0.0]])
        x[0, 0] += 2
        np.testing.assert_array_equal(fit.interaction(x, v), [[2.0, -1.0]])
        self.assertRaises(ValueError, fit.interaction, x[:, :3], v)

    def test_rank_and_omitted_group(self):
        import numpy as np

        x = np.array([[1.0, -1.0, 0.0, 0.0]] * 5)
        x[-1] = [1.0, -1.0, 50.0, -50.0]
        change, s = fit.assess(x, n=2)
        self.assertEqual(change.tolist(), [1, -1, 0, 0])
        self.assertAlmostEqual(s["held"][-1], 0.5)
        self.assertRaises(ValueError, fit.choose, x, n=3)
        self.assertRaises(ValueError, fit.choose, np.abs(x), n=2)

    def test_symmetric_multiplier_crosses_half_precision_boundary(self):
        import numpy as np

        raw = np.zeros((2, 12, 110), dtype="u1")
        raw[:, :, 108:].view("<f2")[:, :, 0] = np.array([1.8916, -1.8916], dtype="<f2")[
            :, None
        ]
        raw = raw.reshape(2, 1320)
        signs = np.array([1, -1])
        a, b = (fit.adjusted(raw, z) for z in (signs, -signs))

        def scale(v):
            return v.reshape(2, 12, 110)[:, :, 108:].view("<f2").astype("d")

        for item in (a, b):
            np.testing.assert_array_equal(item.reshape(2, 12, 110)[:, :, :108], 0)
        np.testing.assert_array_equal(scale(a) - scale(raw), scale(raw) - scale(b))
        np.testing.assert_allclose(
            scale(a)[:, 0, 0] / scale(raw)[:, 0, 0], [1.25, 0.75], atol=0.001
        )
        self.assertRaises(ValueError, fit.adjusted, raw, np.array([1, 0]))

    def test_end_token_is_part_of_success(self):
        qs = [SimpleNamespace(gold=letter) for letter in "ABCC"]
        logits = [[3, 0, 0], [0, 3, 0], [1, 0, 4], [0, 1, 4]]
        rows = [[30, ord(k) - 65, z, 2] for k, z in zip("ABCC", logits, strict=True)]
        result = report.group(qs, rows, list(range(26)))
        self.assertTrue(result["both"])
        self.assertEqual(result["interaction"], 2)
        rows[2][3] = 13
        result = report.group(qs, rows, list(range(26)))
        self.assertEqual(result["first"], 4)
        self.assertEqual(result["right"], 3)
        self.assertFalse(result["stable"])
        self.assertFalse(result["both"])
        self.assertTrue(result["flip"])

    def test_screen_rejects_a_different_stable_success(self):
        def p(f, s):
            return [{"flip": i < f, "stable": i == s} for i in range(2)]

        data = {k: [p(0, 0), p(0, 0)] for k in t.ORDER}
        data[t.SAVED[0]] = [p(1, 0), p(1, 1)]
        self.assertFalse(report.passed(data))
        data[t.SAVED[0]][1] = p(1, 0)
        self.assertTrue(report.passed(data))
        data[t.SAVED[1]][1] = p(1, 0)
        self.assertFalse(report.passed(data))
        data.pop(t.RESET)
        self.assertRaises(ValueError, report.passed, data)

    def test_schedule_and_partitions(self):
        jobs = list(t.jobs())
        self.assertEqual(len({q.key for q in jobs}), 9)
        for prev, job in itertools.pairwise(jobs):
            self.assertIn(prev.marker, job.requires)
        self.assertEqual(t.model(t.RESET), t.model(t.BASE))
        self.assertRaises(ValueError, t.model, "invalid")
        left = {q.prompt for q in t.rows(t.TRAIN)}
        right = {q.prompt for q in t.rows(t.BASE)}
        self.assertEqual((len(left), len(right), len(left & right)), (192, 216, 0))

    def test_observation_validation(self):
        codes = " ".join(map(str, range(100, 126)))
        scores = " ".join(["1"] + ["0"] * 25)
        good = f"{codes}\n0 45 100 2 {scores}\n".encode()
        self.assertEqual(t.decode(good, 1)["results"][0][-1], 2)
        self.assertRaises(ValueError, t.decode, good, 2)
        self.assertRaises(ValueError, t.decode, good.replace(b"45 100", b"45 101"), 1)

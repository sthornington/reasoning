"""Local decision margins, physical controls and the positional replay contract."""

import unittest

import numpy as np

import dense_margin as m
import dense_prefix as p
import dense_stage_report as r

s = m.s
Y, N = s.data.YES, s.data.NO


def fixture():
    labels = np.array([N, N, Y, Y] * 16 + [1488] * 48 + [1050] * 64)
    scores = np.zeros((s.COUNT, s.DIM + 4))
    # In each pair NO trails by 0.1 when it should win and trails by 2 otherwise.
    scores[:64, -4:] = np.tile(
        [[0, -0.1, 400, -8]] * 2 + [[0, -2, 400, -8]] * 2, (16, 1)
    )
    scores[64:112, -4:] = [-1, -0.1, 1488, 0]
    scores[112:, -4:] = [-2, -2, 1050, 1]
    return scores, labels


class Margins(unittest.TestCase):
    def test_pair_index_and_competitors(self):
        x, y = fixture()
        x[65, -4:] = [1.0, 0.6, 1488, -1.0]
        x[112, -4:] = [0, 0.5, 1050, 2.5]
        _gap, _lo, hi, n, p = m.design(x[:, -4:], y)
        np.testing.assert_equal(p, n + 2)
        np.testing.assert_equal(y[n], N)
        np.testing.assert_equal(y[p], Y)
        self.assertTrue(np.isinf(hi[0]))
        self.assertAlmostEqual(hi[2], 0.5)
        self.assertAlmostEqual(hi[64], 0.025)
        self.assertAlmostEqual(hi[65], 0.1)
        self.assertAlmostEqual(hi[112], 0.5)
        x[2, -3] = 0
        self.assertRaises(ValueError, m.design, x[:, -4:], y)
        x, y = fixture()
        y[2] = N
        self.assertRaises(ValueError, m.design, x[:, -4:], y)

    def test_protection_separates_the_three_solutions(self):
        x, y = fixture()
        # Mutually exclusive choices in one group with room for only one move.
        old = np.full(s.DIM, -4)
        old[:3] = 0
        step = np.full(s.DIM, 0.1)
        x[:64, 0] = 11
        x[64:112, 0] = 11
        x[:64, 1] = 10.5
        x[:64, 2] = 3
        # Give the affirmative partner headroom so a constant motion of 1.05 fits.
        x[np.flatnonzero(y == Y), -3] = -6
        edits = m.solve(x, old, step, y)
        z = [np.flatnonzero(a).tolist() for a in edits.values()]
        self.assertEqual(z[:3], [[2], [1], [0]])
        self.assertIn(z[3], ([0], [1]))
        np.testing.assert_equal(edits[m.ARMS[0]], -edits[m.ARMS[-1]])
        for delta in edits.values():
            self.assertEqual(np.count_nonzero(delta), 1)
            self.assertTrue((old + delta >= -4).all())
        self.assertRaises(ValueError, m.solve, x[:-1], old, step, y[:-1])
        x[0, 0] = float("nan")
        self.assertRaises(ValueError, m.solve, x, old, step, y)

    def test_measurement_and_bias_are_different(self):
        a, y = fixture()
        rows = [([], label) for label in y]
        a[:64, 1] = 1
        b = a.copy()
        b[:64, -3] += 0.5
        result = r.paired_effect(a, b, [[1, 1, 0.5]], rows)
        self.assertEqual(result, r.projected_effect(a, [[1, 1, 0.5]], rows))
        np.testing.assert_allclose(result, [32, 0, 0.5, 0.5, 32, 0], atol=1e-8)
        b[np.flatnonzero(y == Y), -3] -= 1
        result = r.paired_effect(a, b, [[1, 1, 0.5]], rows)
        np.testing.assert_allclose(result, [32, 1, 0, 0, 32, 0], atol=1e-8)
        b[64, -3] += 1
        self.assertEqual(r.paired_effect(a, b, [[1, 1, 0.5]], rows)[-2:], (33, 1))

    def test_suffix_reader_requires_complete_repeat(self):
        groups = [[[Y, 0.1, 2.0] for _ in range(128)] for _ in p.MODES]
        raw = "\n".join(" ".join([str(k)] + [f"{Y} 0.1 2"] * 128) for k in p.MODES)
        self.assertEqual(p.validate(p.decode(raw), groups[0]), groups)
        self.assertRaises(ValueError, p.decode, raw[:-8])
        groups[-1][15][1] = 0.2
        self.assertRaises(ValueError, p.validate, groups, groups[0])
        self.assertIn("next==3 ? x.at[0]+1", p.source())

    def test_every_file_gets_independent_actions_and_rollback(self):
        import campaign

        registered = list(campaign.plan())
        jobs = {j.key: j for j in registered}
        self.assertEqual(len(jobs), len(registered))
        for job in [*m.jobs(), *m.later(), p.job()]:
            self.assertEqual(job, jobs[job.key])
        for k in m.ARMS:
            self.assertIn(s.marker(m.RESET), jobs["margin-tools-" + k].requires)
            self.assertIn(
                s.t.marker(m.RESET, "tools"), jobs["margin-blind-" + k].requires
            )
            self.assertEqual(s.t.model(k), s.path(k))
        self.assertEqual(s.t.model(m.RESET), s.path(s.UNIFORM))
        self.assertRaises(ValueError, s.marker, "unknown")


if __name__ == "__main__":
    unittest.main()

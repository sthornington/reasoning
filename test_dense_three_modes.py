"""Prove equivalence to ordinary ridge, pairing invariance and deployment order."""

from itertools import pairwise, product
from types import SimpleNamespace
from unittest import TestCase

import dense_three_mode_trial as r

m = r.fit


class Modes(TestCase):
    def example(self):
        import numpy as np

        qs = [
            SimpleNamespace(group=str(g), side=a, direction=b, code=c)
            for g, a, b, c in product(
                range(5), range(2), range(2), ("word", "ab", "ba")
            )
        ]
        d = m.contrasts(qs)
        rng = np.random.default_rng(1403)
        x = rng.normal(size=(60, 17))
        u = rng.normal(size=60)
        return qs, x, u, d, d.T @ np.arange(5.0)

    def test_ridge_and_control(self):
        import numpy as np

        _, x, u, d, y = self.example()
        a, e, w = m.solve(x, u, y, d, 2)
        self.assertTrue(np.all(e[:-1] >= e[1:]))
        self.assertAlmostEqual(w.sum(), 1)
        ref = np.linalg.solve(
            x.T @ x + m.RIDGE * np.sum(x * x) / len(x) * np.eye(x.shape[1]),
            x.T @ (y - u),
        )
        np.testing.assert_allclose(a[m.FULL], ref)
        np.testing.assert_allclose(a[m.FIRST] + a[m.REST] - a[m.NULL], ref)
        other = m.solve(x, u, -y, d, 2)[0]
        np.testing.assert_allclose(other[m.NULL], a[m.NULL])
        self.assertFalse(np.allclose(a[m.FIRST], a[m.RANDOM]))

    def test_permute_examples(self):
        import numpy as np

        qs, x, u, d, y = self.example()
        p = np.random.default_rng(705).permutation(len(qs))
        rev = m.contrasts([qs[i] for i in p])
        np.testing.assert_allclose(rev, d[:, p])
        a = m.solve(x, u, y, d, 2)[0]
        b = m.solve(x[p], u[p], y[p], rev, 2)[0]
        for arm in m.EDITS:
            np.testing.assert_allclose(a[arm], b[arm], atol=1e-8)
        with self.assertRaises(ValueError):
            m.solve(x, u, y + 1, d, 2)
        with self.assertRaises(ValueError):
            m.contrasts(qs[1:] + qs[1:2])

    def test_study(self):
        for p in (r.PANEL, r.TOOLS):
            jobs = list(r.jobs(p))
            self.assertEqual(
                [j.marker for j in jobs], [r.marker(p, a) for a in m.ORDER]
            )
            for x, y in pairwise(jobs):
                self.assertIn(x.marker, y.requires)
            self.assertIn(m.READY, jobs[0].requires)
        self.assertIn(r.marker(r.PANEL, m.RESET), next(r.jobs(r.TOOLS)).requires)
        self.assertEqual(r.stage().gain.BASE, m.BASE)
        self.assertEqual(r.stage().runner.EXE, r.prior.runner.EXE)
        self.assertEqual(r.fresh.stage().gain.BASE, r.fresh.fit.BASE)
        with self.assertRaises(ValueError):
            r.marker(r.PANEL, "unknown")

    def test_report_separates_readout_from_reply(self):
        import dense_three_mode_report as report

        z = report.fresh
        qs = z.panel.generate(z.SEED)[z.s.TEST]
        gold = [[q.uid, q.answer, 1, True, z.panel.t.DIRECT] for q in qs]
        reply = [a[:] for a in gold]
        reply[0][3] = False
        values = [1.0 if q.answer in ("YES", "A") else -1.0 for q in qs]
        out = {a: gold for a in (report.prev.TEACHER, *m.ORDER[:-1])}
        out[m.FIRST] = reply
        lines = report.task_results(qs, out, {m.FIRST: values})
        self.assertIn("| first | answer | 1152 | 1152 | 1151 | 1 | 0 | 0 | 1 |", lines)
        self.assertIn("| first | complete | 96 | 96 | 95 | 1 | 0 | 0 | 1 |", lines)
        self.assertTrue(
            any(
                x.startswith(
                    f"| random | first | both | {qs[0].kind} | 0 | 1 | 0 | 1 | 7 | -1 |"
                )
                for x in lines
            )
        )
        self.assertFalse(any("Thought" in v for v in lines))

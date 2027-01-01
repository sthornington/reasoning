"""Only the crossed component of a teacher response reaches the transferred target."""

from unittest import TestCase

import numpy as np

import dense_three_selection_report as r

f = r.fit
t = f.teacher
z = r.trial


class Selection(TestCase):
    def test_calibration_signs(self):
        qs = t.data.questions()

        def signal(q):
            return (1 - 2 * q.query) * (q.left - q.right)

        rows = t.questions()
        y = np.array([signal(q) * (1 if q.direction else -1) for q in rows])
        margins = 2 * np.arctanh(0.5 * y)
        data = {a: margins for a in t.ARMS}
        data[t.ROLE] = margins * 0
        result = f.transfer(qs, data)
        expected = np.array(
            [
                signal(q) * (1 if q.direction else -1) * (-1 if q.code == "ba" else 1)
                for q in qs
            ]
        )
        np.testing.assert_allclose(result[:, 0], 0.5 * f.AMPLITUDE * expected)
        np.testing.assert_allclose(result[:, 1], result[:, 0])
        np.testing.assert_allclose(result[:, 2], 0)
        # Changing the answer key alone cannot change a transferred interaction.
        np.testing.assert_allclose(
            result, f.transfer([q._replace(answer="x") for q in qs], data)
        )
        with self.assertRaises(ValueError):
            f.transfer(qs[:-1], data)

    def test_preference_does_not_transfer(self):
        qs = t.data.questions()
        data = {
            a: [(q.query * 2 - 1) * (q.world + 1) for q in t.questions()]
            for a in t.ARMS
        }
        np.testing.assert_allclose(f.transfer(qs, data), 0, atol=1e-11)

    def test_frozen_conditions(self):
        jobs = [f.job(), *(j for p in z.PANELS for j in z.jobs(p))]
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertTrue(
            set(r.milestones()) <= {j.marker for j in jobs} | {z.fresh.DEST}
        )
        self.assertNotIn(z.fresh.DEST, f.job().requires)
        self.assertNotIn(z.fresh.READY, f.job().requires)
        for p in z.PANELS:
            for j in z.jobs(p):
                self.assertEqual(j.marker, z.marker(p, j.command[-1]))
                self.assertEqual(j.command[-3], z.SCRIPT.name)
                self.assertIn(z.previous.marker(z.NEW, f.RESET), j.requires)
        self.assertEqual(z.stage(z.NEW).cases.READY, z.fresh.READY)

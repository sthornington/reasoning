"""Test the activation exchanges and the boundary between diagnostic and real runs."""

from unittest import TestCase

import numpy as np

import dense_three_action_report as study

fit, cross, teacher, trial = study.fit, study.cross, study.teacher, study.trial


class ActionTests(TestCase):
    def test_argument_controls(self):
        f = study.fields
        seq = [50, 71, 72, 73, 74, 75, 76, 77, 78, 80]
        self.assertEqual(f.span(seq, [71, 72, 73]), 1)
        self.assertEqual(f.command(0, seq, 1, 2), [19267, 4061, 71, 72, 2])
        self.assertEqual(f.command(1, seq, 1, 7), [1488, 34112, 1032, *seq[1:8], 2])
        for invalid in (seq + seq, seq[:2]):
            with self.assertRaises(ValueError):
                f.span(invalid, [71, 72, 73])
        with self.assertRaises(ValueError):
            f.command(0, seq, 1, 4)
        self.assertIn("bridge.start=arm==5 ? initial", f.program())

    def test_single_opening(self):
        text = cross.program()
        self.assertIn("if(step==0)", text)
        self.assertIn("bridge.decision=saved;", text)
        self.assertIn("} else best=bridge.choose(p,best);", text)
        f, w, y = teacher.IDS[:3]
        low = [0, 0, 3, 3, f, w, y, f, 0.2, 0.9]
        high = [0, 0, 3, f, f, w, y, f, 0.86, 0.99]
        cross.check_point(low, 1, [3, f, 3, w, f, 3], [3])
        cross.check_point(high, 1, [f, f, w, w, f, f], [f])
        with self.assertRaises(ValueError):
            cross.check_point(low, 1, [3, f, w, w, f, 3], [3])
        with self.assertRaises(ValueError):
            cross.check_point(high, 1, [f, f, w, w, f, 3], [f])

    def test_direction_and_orthogonal_control(self):
        self.assertEqual(sorted(teacher.INDEX), list(range(10)))
        op = teacher.operator()
        vals = (
            np.random.default_rng(13)
            .normal(size=(10, len(teacher.probe.LAYERS), teacher.probe.D))
            .astype("<f4")
        )
        for name in (teacher.EARLY, teacher.LATE, teacher.SHAM):
            site, raw = op.patch(vals, name)
            h = vals[:, teacher.probe.LAYERS.index(site)]
            delta = np.frombuffer(raw, dtype="<f4").reshape(h.shape)
            actual = h[np.arange(10) ^ 1] - h
            if name == teacher.SHAM:
                self.assertFalse(np.allclose(actual, delta))
                np.testing.assert_allclose(
                    np.linalg.norm(actual, axis=1),
                    np.linalg.norm(delta, axis=1),
                    rtol=1e-5,
                )
            else:
                np.testing.assert_allclose(actual, delta)
            np.testing.assert_allclose(delta[::2] + delta[1::2], 0)

    def test_pair_offset(self):
        rng = np.random.default_rng(11)
        expected = rng.normal(size=(20, 3))
        rows = fit.split_change(expected)
        self.assertEqual(rows.shape, (40, 3))
        np.testing.assert_allclose(fit.contrasts(rows), expected, atol=1e-11)
        for i, j in teacher.PAIRS:
            np.testing.assert_allclose(rows[i::10] + rows[j::10], 0, atol=1e-11)
        np.testing.assert_allclose(fit.center(rows).sum(axis=1), 0, atol=1e-11)

    def test_untouched_positions(self):
        rng = np.random.default_rng(42)
        guard = rng.normal(size=(11, 26))
        inputs = rng.normal(size=(24, 26))
        free = fit.protected(inputs, guard)
        np.testing.assert_allclose(guard @ free.T, 0, atol=1e-10)
        np.testing.assert_allclose(free, fit.protected(free, guard), atol=1e-10)
        with self.assertRaises(ValueError):
            fit.protected(inputs, guard.T)

    def test_action_alignment(self):
        rows = np.array([[19267, 0.0, 0.0, 0.0, 0.0]] * 960)
        soft = fit.probabilities(rows)
        np.testing.assert_allclose(soft[0], [0.25, 0.25, 0.5])
        self.assertEqual([study.action(t) for t in teacher.IDS], [0, 1, 2, 2])
        self.assertEqual(study.action(5), -1)
        with self.assertRaises(ValueError):
            fit.probabilities(rows[:5])

    def test_independent_jobs(self):
        jobs = [*cross.jobs(), *study.fields.jobs(), teacher.job(), fit.job()]
        for p in trial.PANELS:
            jobs.extend(trial.jobs(p))
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertTrue(set(study.milestones()) <= {j.marker for j in jobs})
        self.assertEqual(trial.stage().vector(fit.RESET), cross.fit.path(fit.BASE))
        self.assertNotEqual(trial.stage().x.stage().binary(trial.t.MAIN), cross.EXE)
        self.assertNotIn(teacher.READY, [j.marker for j in trial.jobs(trial.TOOLS)])

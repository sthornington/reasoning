import unittest
from dataclasses import replace
from unittest.mock import patch

import dense_three_action_exit_mentor_report as r
import dense_three_action_exit_teacher as teacher

m, s, u, v, a = r.m, r.surgery, r.u, r.serve, r.a


class MentorTest(unittest.TestCase):
    def test_family_holdout(self):
        import numpy as np

        rng = np.random.default_rng(817)
        folds = np.repeat(np.arange(m.FOLDS), 5)
        x = rng.standard_normal((len(folds), 7))
        y = np.eye(9)[rng.integers(9, size=len(x))]
        before = m.omitted(x, y, folds)
        y[folds == 2] = np.roll(y[folds == 2], 1, axis=1)
        changed = m.omitted(x, y, folds)
        np.testing.assert_array_equal(changed[folds == 2], before[folds == 2])
        self.assertGreater(np.abs(changed - before).max(), 1e-3)
        np.testing.assert_allclose(changed.sum(1), 1)
        with self.assertRaises(ValueError):
            m.omitted(x, y, [1] * len(y))

    def test_control_and_mixture(self):
        import numpy as np

        groups = [(i % 2, "math", "train", i // 6) for i in range(12)] + [
            (1, "game", "train", 1)
        ]
        perm = m.permutation(groups)
        self.assertEqual(perm, m.permutation(groups))
        self.assertEqual(sorted(perm), list(range(len(groups))))
        self.assertEqual([i for i, j in enumerate(perm) if i == j], [12])
        self.assertEqual(groups, [groups[i] for i in perm])
        direct = np.eye(len(groups))
        deep = np.roll(direct, 1, axis=0)
        targets = m.targets(direct, direct, deep, perm)
        np.testing.assert_array_equal(targets[m.SELF], direct)
        np.testing.assert_array_equal(2 * targets[m.DEEP], direct + deep)
        np.testing.assert_array_equal(2 * targets[m.SHAM], direct + deep[perm])

    def test_center_and_control(self):
        import numpy as np

        rng = np.random.default_rng(466)
        x = rng.normal(size=(40, 10)) * 0.1 + 0.15
        y = np.eye(9)[rng.integers(9, size=len(x))]
        w = rng.normal(size=(9, 11))
        basis = np.eye(10)[:3]
        sham = np.eye(10)[3:6]
        edits = s.edits(x, y, w, basis, sham)
        self.assertEqual(tuple(edits), s.ARMS)
        self.assertAlmostEqual(edits[s.DROP][1], edits[s.MATCH][1])
        original = m.predict(x, w)
        for arm, (new, _, _) in edits.items():
            np.testing.assert_allclose(
                m.predict(x, new).mean(0), original.mean(0), atol=1e-6
            )
            if arm in (s.FIT, s.CONTROL):
                self.assertLess(
                    np.linalg.norm(m.predict(x, new) - y), np.linalg.norm(original - y)
                )
        np.testing.assert_array_equal(edits[s.DROP][0][:, :3], 0)
        np.testing.assert_array_equal(edits[s.ONLY][0][:, 3:-1], 0)
        np.testing.assert_allclose(edits[s.FLIP][0][:, :3], -w[:, :3])
        summed = m.predict(x, edits[s.ONLY][0]) + m.predict(x, edits[s.DROP][0])
        np.testing.assert_allclose(summed, original + original.mean(0), atol=1e-6)
        with self.assertRaises(ValueError):
            s.edits(x, y, w, basis * 2, sham)

    def test_untouched_evaluations_and_deployment(self):
        self.assertTrue({a.TRAIN, *a.DEV}.isdisjoint(a.TEST))
        with self.assertRaises(ValueError):
            u.marker(a.TRAIN)
        with self.assertRaises(ValueError):
            u.head(11, m.DEEP)
        for d in a.DEPTHS:
            self.assertEqual(u.head(d, u.RESTORE), u.head(d, m.BASE))
        for device, count in ((v.CPU, 192), (v.GPU, 1152)):
            stage = v.stage()
            self.assertEqual(len(set(stage.inputs(device))), count)
            self.assertEqual(stage.condition(device, len(v.ORDER)), (7, m.BASE))
            self.assertIn(v.marker(device, len(v.ORDER)), list(r.milestones()))
        self.assertEqual(len(set(u.KEYS)), 45)
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), 16)
        self.assertEqual(len({job.key for job in jobs}), len(jobs))
        self.assertEqual(len({job.marker for job in jobs}), len(jobs))
        for job in jobs[5:]:
            self.assertTrue({u.marker(s) for s in a.TEST} <= set(job.requires))

    def test_configuration_carries_physical_depth(self):
        with (
            patch.object(u, "checked"),
            patch.object(v, "read", return_value={"digest": "test"}),
            patch.object(v, "checksum"),
            patch.object(v.t.native, "built"),
            patch.object(v.a.t, "checked", return_value={v.a.z.EDGE: ({},)}),
        ):
            for i in range(len(v.ORDER) + 1):
                config = v.config(v.CPU, i)
                self.assertEqual(
                    (config["depth"], config["arm"]), v.stage().condition(v.CPU, i)
                )

    def test_teacher_lock_and_recheck(self):
        job = next(j for j in a.jobs() if j.key == "portable-exit-teacher")
        shared = teacher.shared(job)
        self.assertEqual(shared.command[:2], ("flock", ".local/exit-teacher.lock"))
        self.assertEqual(shared.marker, job.marker)
        with self.assertRaises(ValueError):
            teacher.shared(replace(job, key="other"))
        with (
            patch.object(a, "jobs", return_value=[job]),
            patch.object(a, "validate"),
            patch.object(a, "fresh") as fresh,
            patch.object(teacher.Path, "is_file", return_value=True),
            patch.object(teacher.subprocess, "run") as run,
        ):
            teacher.run()
            run.assert_not_called()
            self.assertEqual(
                fresh.return_value.reference.return_value.checked.call_count,
                len(a.TEST) * len(r.p.ref.MODES),
            )

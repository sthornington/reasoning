import copy
import unittest

import torch

import campaign
import command_starts
import rule_reuse as a


class DirectionReuse(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(452)

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=rng)

        self.parent = (rand(8, 31), rand(20, 8))
        self.donor = (rand(8, 31), rand(20, 8))
        self.xy = a.p.basis(self.parent)
        self.grad = rand(2, 8, 8)
        self.edited = (rand(7, 31), self.donor[1][:, :7])

    def test_known_omitted_component_and_projection(self):
        eye = torch.eye(16, dtype=torch.double)
        donor = (self.donor[0], eye[:, :8])
        edited = (self.edited[0], eye[:, 1:8])
        q = eye[:, :8].clone()
        q[:, 0] = 0.6 * q[:, 0] + 0.8 * eye[:, 9]
        (u, j), share = a.transfer(q, donor, edited)
        self.assertAlmostEqual(share, 0.36, places=12)
        self.assertAlmostEqual(abs(float(u[0, j])), 1, places=12)
        with self.assertRaises(ValueError):
            a.transfer(eye[:, 8:], donor, edited)
        with self.assertRaises(ValueError):
            a.transfer(q, donor, (edited[0], edited[1] * 0))

    def test_basis_change_does_not_change_direction(self):
        q, _ = self.xy
        donor = tuple(x.flip(i) for i, x in enumerate(self.donor))
        edit = tuple(x.flip(i) for i, x in enumerate(self.edited))
        (u, i), s = a.transfer(q, self.donor, self.edited)
        (v, j), t = a.transfer(q.flip(1), donor, edit)
        self.assertAlmostEqual(s, t, places=12)
        self.assertAlmostEqual(abs(float(u[:, i] @ v[:, j].flip(0))), 1.0, places=12)

    def test_rank_displacement_and_optimality(self):
        exports, info = a.project(
            self.parent, self.xy, self.grad, self.donor, self.edited
        )
        a.verify(info)
        self.assertEqual(set(exports), set(a.r.REUSE))
        original = self.parent[1] @ self.parent[0]
        for k, (x, y) in exports.items():
            self.assertEqual(x.shape, (7, 31))
            self.assertEqual(y.shape, (20, 7))
            error = original - y.double() @ x.double()
            self.assertAlmostEqual(
                float(error.square().sum() / original.square().sum()),
                info[k]["rounded_removed"],
                places=11,
            )
        g = self.grad.sum(0)
        gain = -torch.linalg.eigvalsh((g + g.T) / 2)[0]
        self.assertAlmostEqual(
            float(gain), info[a.NEW]["missing"] + info[a.NEW]["seen"], places=12
        )
        for key, field, bad in [
            (a.NEW, "seen", -1e6),
            (a.TRANSFER, "share", 0),
            (a.NEW_FLIP, "rounded_removed", 1.1),
            (a.TRANSFER_FLIP, "overlap", 1),
            (a.NEW, "error", float("nan")),
        ]:
            altered = copy.deepcopy(info)
            altered[key][field] = bad
            with self.assertRaises(ValueError):
                a.verify(altered)

    def test_no_evaluation_data_in_direction_fit(self):
        tasks = list(campaign.plan())
        job = a.job()
        self.assertEqual(tasks.count(job), 1)
        self.assertIn(a.f.marker(a.PARENT), job.requires)
        self.assertIn(a.f.marker(a.m.COMMAND), job.requires)
        self.assertNotIn(a.r.marker("teacher"), job.requires)
        self.assertNotIn(a.work.REFERENCE, job.requires)
        for k in a.r.REUSE:
            self.assertNotIn(k, a.r.TRAINED)
            self.assertIn(k, a.r.rm.WORK_FILES)
            self.assertEqual(a.f.marker(k), job.marker)
            tests = [t for t in tasks if t.key.endswith("-" + k)]
            self.assertEqual(len(tests), 10)
            replay = next(command_starts.jobs([k]))
            self.assertIn(replay, tests)
            lookup = next(t for t in tests if t.key.startswith("independent-direct-"))
            self.assertIn(lookup.marker, replay.requires)
            self.assertLess(tasks.index(lookup), tasks.index(replay))
            for t in tests:
                self.assertGreater(tasks.index(t), tasks.index(job))
            trial = a.r.trial(k)
            self.assertEqual(tasks.count(trial), 1)
            self.assertIn(job.marker, trial.requires)

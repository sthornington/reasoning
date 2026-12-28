"""Test the intervention, directional asymmetry, site selection and restoration."""

import unittest

import torch

import month_trace as m


class Month(unittest.TestCase):
    def test_local(self):
        proj = torch.nn.Linear(4, 4, bias=False)
        proj.requires_grad_(False)
        ends = torch.tensor([2, 3, 1, 2])
        x = torch.randn(4, 5, 4)
        before = proj(x)
        for stride in (1, 2):
            with m.swap(proj, ends, stride):
                result = proj(x)
                expected = before.clone()
                for i in range(4):
                    expected[i, ends[i]] = before[i ^ stride, ends[i ^ stride]]
                self.assertTrue(torch.equal(result, expected))
            self.assertTrue(torch.equal(proj(x), before))
        with self.assertRaises(ValueError), m.scale(proj, 0.75):
            torch.testing.assert_close(proj(x), 0.75 * before)
            raise ValueError("Interrupt")
        self.assertTrue(torch.equal(proj(x), before))
        with self.assertRaises(ValueError), m.swap(proj, ends, 1):
            raise ValueError("Interrupt")
        self.assertTrue(torch.equal(proj(x), before))

    def test_choose(self):
        raw = {"margin": [3, -2] * 24}
        scan = {key: {"margin": [2, 0] * 24} for key in m.SITES}
        scan["attention-8"] = {"margin": [0, 2] * 24}
        scan["attention-7"] = {"margin": [4, -1] * 24}
        scan["mlp-10"] = raw
        self.assertEqual(m.choose(raw, scan), ["attention-8", "attention-7"])
        self.assertEqual(m.effect(raw, scan["attention-8"]), [3.5, 4, 3, 3.5])
        self.assertEqual(
            m.exhibit_counts(raw, scan["attention-8"], scan["attention-7"]), (12, 12)
        )
        self.assertEqual(m.exhibit_counts(raw, scan["attention-7"], raw), (0, 0))
        a = {"correct": [True, True, False, False]}
        b = {"correct": [True, False, False, True]}
        self.assertEqual(m.transitions(a, b, 0), (1, 1, 0, 0))
        self.assertEqual(m.transitions(a, b, 1), (1, 1, 1, 1))

    def test_schedule(self):
        import campaign

        jobs = list(campaign.plan())
        pos = {task.marker: i for i, task in enumerate(jobs)}
        for k in m.FILES:
            job = m.job(k)
            self.assertEqual(jobs[pos[job.marker]], job)
            for dep in job.requires:
                self.assertLess(pos[dep], pos[job.marker])

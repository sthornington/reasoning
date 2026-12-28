import unittest
from unittest.mock import Mock

import torch

import campaign
import rule_cross as c


class ProjectionTransfer(unittest.TestCase):
    def test_separate_recipient_and_teacher(self):
        task = c.job()
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(task), 1)
        self.assertEqual(task.command, ("./torch-run", "rule_cross.py"))
        self.assertEqual(len(set(c.ARMS)), 6)
        self.assertIn(c.r.marker("teacher", "train"), task.requires)
        self.assertNotIn(c.f.marker(c.n.PARENT), task.requires)
        for k in c.RANKS:
            self.assertNotEqual(c.path(k), c.f.path(k))
        self.assertTrue(
            all(
                any(j.marker == p for j in jobs[: jobs.index(task)]) or p.exists()
                for p in task.requires
            )
        )

    def test_rectangular_factors(self):
        dims = (23, 17)
        sites = [2, 5]
        params = c.f.dl.init([range(23), range(23)], "cpu", hidden=17)
        tensors = c.tensors(sites, params, 8, dims)
        self.assertEqual(tensors["5.output"].shape, (17, 8))
        self.assertEqual(tensors["2.input"].shape, (8, 23))
        self.assertEqual(c.f.dl.adapter(torch.zeros(3, 23), *params[0]).shape, (3, 17))
        self.assertRaises(ValueError, c.tensors, sites, params, 4, dims)
        self.assertRaises(ValueError, c.tensors, sites, params, 8, dims[::-1])
        self.assertRaises(ValueError, c.tensors, sites, params[:1], 8, dims)

    def test_exact_request_order_and_token_budget(self):
        raw = Mock()
        raw.generate.side_effect = lambda prompts, budget: list(prompts)
        batch = c.Batches(raw)
        prompts = list(range(2 * c.BATCH + 1))
        self.assertEqual(batch.generate(prompts, 24), prompts)
        self.assertEqual(raw.generate.call_count, 3)
        self.assertRaises(ValueError, batch.generate, prompts, 768)

    def test_recovery_counts_only_original_losses(self):
        self.assertEqual(
            c.retention({1, 2, 3}, {3, 4}, {1, 3, 4, 5}, {1, 2, 4}),
            (4, 3, 2, 1, 2, 1, 1, 2),
        )
        self.assertEqual(c.retention({1}, {1, 2}, {1, 2}, {1})[-2:], (0, 0))

    def test_reject_missing_control(self):
        self.assertRaises(
            ValueError, c.validate, {"layers": [], "results": {}, "files": {}}
        )
        self.assertRaises(ValueError, c.path, c.BASE)

    def test_native_fourteen_screen(self):
        import rule_baseline as b

        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(b.job()), 1)
        self.assertNotEqual(c.DONE, b.DONE)
        self.assertNotEqual(c.SOURCE, b.SOURCE)
        self.assertNotIn(c.f.marker(c.n.PARENT), b.job().requires)
        self.assertEqual(c.direct.LIMIT, 24)

    def test_initial_actions_include_every_control(self):
        rows = [
            {"actions": [[kind, "", 1]]}
            for kind in ["answer", "cutoff", "invalid", "facts", "web"]
            + ["cutoff"] * 139
        ]
        self.assertEqual(c.first_counts(rows), [1, 1, 1, 140, 1])
        self.assertRaises(ValueError, c.first_counts, rows[:-1])
        rows[0]["actions"][0][0] = "wrong"
        self.assertRaises(ValueError, c.first_counts, rows)

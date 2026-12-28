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

    def test_preflight_precedes_fourteen_fit(self):
        import rule_baseline as b

        task = c.job(c.FOURTEEN)
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(task), 1)
        self.assertIn(b.DONE, task.requires)
        self.assertLess(jobs.index(b.job()), jobs.index(task))
        self.assertEqual(len(set(c.REPLAY)), 24)
        self.assertEqual(task.command, ("./torch-run", "rule_cross.py", "--fourteen"))
        self.assertNotEqual(task.marker, c.DONE)
        for k in c.RANKS:
            self.assertNotEqual(c.path(k), c.path(k, c.FOURTEEN))

    def test_recomputation_preserves_hook_gradients_and_restores_modules(self):
        from types import SimpleNamespace

        modules = [
            torch.nn.Linear(4, 4, bias=False).requires_grad_(False) for _ in range(8)
        ]
        body = SimpleNamespace(layers=[SimpleNamespace(mlp=m) for m in modules])
        x = torch.randn((4, 4))
        scale = torch.tensor(0.5, requires_grad=True)

        def change(module, args, out):
            return out + args[0] * scale

        def evaluate():
            y = x
            hook = modules[4].register_forward_hook(change)
            try:
                for m in modules:
                    y = m(y)
                return torch.autograd.grad(y.square().sum(), scale)[0]
            finally:
                hook.remove()

        expected = evaluate()
        with c.recompute(body):
            actual = evaluate()
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(all("forward" not in vars(m) for m in modules))
        self.assertNotEqual(float(actual), 0)

    def test_wrong_month_and_complete_pairs(self):
        qs = c.r.validate_cases()["eval"]
        scores = {
            "minimal": {("a", "mismatch", True), ("b", "reading", False)},
            "puzzles": {q.uid for q in qs[:3]},
        }
        z = c.paired_tasks(scores)
        self.assertEqual(z["mismatch"], {("a", "mismatch", True)})
        self.assertEqual(len(z["logic"]), 1)
        self.assertEqual(len(z["riddle"]), 0)

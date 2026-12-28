"""Verify target filtering, loss alignment, gradients, and independent scoring paths."""

import functools
import operator
import unittest
from types import SimpleNamespace

import torch

import gate_trial
import rule_direct as direct
import rule_fit as fit
import state_tools

r = fit.r


class Teaching(unittest.TestCase):
    def test_loss_aligns_different_token_lengths(self):
        targets = [[3, 4, 2], [3, 5, 6, 2], [6, 2], [1, 2]]
        labels = torch.tensor(functools.reduce(operator.iadd, targets, []))
        values = torch.zeros(len(labels), 7, requires_grad=True)
        loss = fit.objective(values, labels, targets)
        self.assertAlmostEqual(
            float(loss.detach()),
            float(
                torch.log(torch.tensor(7.0)) + fit.LAMBDA * torch.log(torch.tensor(2.0))
            ),
            places=5,
        )
        loss.backward()
        for idx, alt in [(1, 5), (4, 4), (7, 1), (9, 6)]:
            self.assertGreater(values.grad[idx, alt], values.grad[idx, 0])
            self.assertLess(values.grad[idx, labels[idx]], 0)
        self.assertRaises(ValueError, fit.distinguishing, [1, 2], [1, 3, 2])

    def test_leakage_and_balance(self):
        qs = r.panels()["train"][:8]
        rows = [{"uid": q.uid, "pred": q.answer} for q in qs]
        ok = {q.uid: i != 0 for i, q in enumerate(qs)}
        keep = fit.paired(qs, rows, ok)
        self.assertEqual(len(keep), 3)
        self.assertEqual(keep[0][0][0], qs[2].uid)
        self.assertRaises(ValueError, fit.paired, r.panels()["eval"][:8], rows, ok)
        rows[4]["pred"] = "bad"
        self.assertRaises(ValueError, fit.paired, qs, rows, ok)
        steps = fit.schedule(11)
        self.assertEqual(steps, fit.schedule(11))
        for i in range(0, len(steps), 3):
            self.assertEqual(
                sorted(functools.reduce(operator.iadd, steps[i : i + 3], [])),
                list(range(11)),
            )

    def test_optimization_and_removal(self):
        mod = torch.nn.Linear(12, 6, bias=False).requires_grad_(False)
        body = SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=mod))]
        )
        inputs = torch.ones(3, 12)
        baseline = mod(inputs)
        a, b = [torch.nn.Parameter(torch.ones(*shape)) for shape in ((8, 12), (6, 8))]
        with fit.install(body, [0], [(a, b)]):
            result = mod(inputs)
            result.sum().backward()
            self.assertGreater(a.grad.abs().sum(), 0)
            self.assertGreater(b.grad.abs().sum(), 0)
        self.assertTrue(torch.equal(mod(inputs), baseline))

    def test_delivery(self):
        independent = {t.key: t for t in gate_trial.jobs()}
        for k in r.FILES:
            self.assertIn(r.marker("teacher", "train"), fit.job(k).requires)
            self.assertNotIn(r.marker("teacher"), fit.job(k).requires)
            self.assertIn(fit.s.DONE, fit.job(k).requires)
            for t in (
                r.trial(k),
                direct.job(k),
                *state_tools.jobs("direct", [k]),
                *r.z.jobs([k]),
            ):
                self.assertIn(fit.marker(k), t.requires)
            self.assertIn(
                state_tools.marker(k, "direct"),
                independent["independent-direct-" + k].requires,
            )
            self.assertEqual(r.z.adapter_base(k), state_tools.adapter_files(k)[0])
            self.assertEqual(fit.path(k), state_tools.adapter_files(k)[1])

    def test_short_budget_no_hints(self):
        tasks = r.panels()["eval"][:4]

        def generate(prompts, budget):
            self.assertEqual(budget, 24)
            self.assertEqual(prompts, [(r.live.DIRECT, q.prompt) for q in tasks])
            return [(q.answer, 3, True) for q in tasks]

        engine = SimpleNamespace(generate=generate)
        data = direct.collect("teacher", engine, tasks, 4)
        data["plan"] = {"role": "teacher"}
        data["checksum"] = r.digest(data)
        self.assertEqual(sum(direct.validate(data, data["plan"], tasks)[1].values()), 4)
        data["rows"][0]["pred"] = "bad"
        self.assertRaises(ValueError, direct.validate, data, data["plan"], tasks)

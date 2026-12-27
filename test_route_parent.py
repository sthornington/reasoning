"""Verify the full-width route update and its deployment dependencies."""

import unittest

import torch

import parent_deploy as p
import route_parent as r


class ParentTest(unittest.TestCase):
    def test_change_has_matching_head_norm_and_wraps(self):
        x = torch.arange(8 * 3).reshape(8, 3).float()
        w = torch.zeros_like(x, dtype=torch.bfloat16)
        update = r.moved(w, x, "transfer", 2)
        control = r.moved(w, x, "rotate", 2)
        self.assertEqual(control.dtype, w.dtype)
        self.assertTrue(torch.equal(control[:2], update[-2:]))
        self.assertTrue(torch.equal(control[2:], update[:-2]))
        self.assertEqual(control.float().norm().item(), update.float().norm().item())
        self.assertTrue(torch.equal(w, torch.zeros_like(w)))
        with self.assertRaises(ValueError):
            r.moved(w, x, "transfer", 3)
        with self.assertRaises(ValueError):
            r.moved(w, x[:3], "transfer", 2)
        with self.assertRaises(ValueError):
            r.moved(w, x, "plain", 2)

    def test_new_arms_must_pass_reload_before_standalone(self):
        self.assertEqual(len(set(r.SITES)), 12)
        self.assertEqual(set(r.candidates(r.SEED)), {r.name(a) for a in r.ARMS})
        tasks = {t.key: t for t in p.jobs()}
        for a in r.ARMS:
            name = r.name(a)
            self.assertIn(r.done(a), tasks["mcp-" + name].requires)
            self.assertIn(r.done(a), tasks["parent-q4-" + a].requires)
            self.assertIn(p.study.done(p.tag(a)), tasks["parent-long-" + a].requires)
            self.assertIn(
                p.pr.ROOT / "student/complete.json", tasks["parent-check-" + a].requires
            )

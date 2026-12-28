"""Apply an unchanged repair across shapes without source-student weights."""

import unittest

import torch

import gate_trial
import layer_reserve as z
import state_tools
import work_relearn as r
import work_repeat


class Relearning(unittest.TestCase):
    def test_whole_and_separate_answers(self):
        cases = z.live.fresh()[:6]
        ids = [q.uid.rsplit("-", 1)[0] for q in cases[::2]]
        a = {q.uid: i in (0, 1, 2) for i, q in enumerate(cases)}
        b = {q.uid: i in (3, 4) for i, q in enumerate(cases)}
        self.assertEqual(r.observed(cases, [a, b], set(ids)), (1, 2, {"balance": 1}))
        self.assertEqual(
            r.observed(cases, [a, b], set(ids[1:])), (0, 1, {"balance": 1})
        )
        self.assertRaises(ValueError, r.observed, cases, [a, b], {"other"})
        b.pop(cases[1].uid)
        self.assertRaises(ValueError, r.observed, cases, [a, b], set(ids))

    def test_closure_requires_both_variants(self):
        record = {
            "rows": [{"uid": k} for k in ("first-a", "first-b", "last-a", "last-b")],
            "calls": [
                [1, [[7, "early"], [6, "closed"], [9, "closed"]]],
                [2, [[7, "closed"], [6, "limit"]]],
            ],
        }
        self.assertEqual(r.closed_pairs(record), {"last"})
        self.assertEqual(
            r.ending_pairs(record),
            {"first": ("early", "closed"), "last": ("closed", "closed")},
        )
        record["calls"][0][1][0][1] = "unknown"
        self.assertRaises(ValueError, r.ending_pairs, record)
        record["calls"][0][1][0][1] = "early"
        record["rows"].reverse()
        record["rows"][0]["uid"] = "other-b"
        self.assertRaises(ValueError, r.closed_pairs, record)

    def test_sizes_and_originals(self):
        gen = torch.Generator().manual_seed(144)
        for width, rank in ((384, 3), (512, 8)):
            a = torch.randn(rank, width, generator=gen).half()
            b = torch.randn(19, rank, generator=gen).half()
            saved = a.clone()
            actions = {0: torch.randn(41, width, generator=gen)}
            plain = {0: torch.randn(37, width, generator=gen)}
            old = [(a, b)]
            pairs = r.learn(old, actions, plain)
            edits, stats = r.controls(old, pairs)
            self.assertEqual(set(edits), set(r.f.LOCAL))
            for k, vals in edits.items():
                self.assertTrue(torch.equal(vals[0][1], b))
                self.assertLess(r.o.summary(stats[k])[2], 0.001)

            def project(x, y):
                return x @ y.float().T

            d = pairs[0][0]
            self.assertLess(
                project(plain[0], d).norm(), 0.05 * project(plain[0], a).norm()
            )
            self.assertLess(
                project(actions[0], d.float() - a.float()).norm(),
                0.05 * project(actions[0], a).norm(),
            )
            self.assertTrue(torch.equal(a, saved))
            self.assertRaises(ValueError, r.learn, old, {}, plain)

    def test_controls_share_the_same_narrow_base(self):
        self.assertEqual(r.PARENT, r.f.PRIMARY[1])
        self.assertEqual(r.job().requires, (r.f.marker("cut"),))
        for k in r.f.LOCAL:
            self.assertEqual(z.adapter_base(k), r.f.model(r.PARENT))
            self.assertEqual(r.f.receipt(k), r.DONE)
            self.assertIn(k, gate_trial.FILES)
            self.assertIn(k, work_repeat.FILES)
            self.assertIn(r.DONE, next(state_tools.jobs("direct", (k,))).requires)
            self.assertIn(r.DONE, next(z.jobs((k,))).requires)

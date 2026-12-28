import unittest
from collections import Counter

import torch

import campaign
import rule_fit as f
import rule_work as w

r = w.r


class VerifiedWork(unittest.TestCase):
    def test_assignments_and_rotations_preserve_targets(self):
        qs = r.panels()["train"]
        pairs = [
            [(q.uid, q.prompt, q.answer) for q in qs[i : i + 2]]
            for i in range(0, len(qs), 2)
        ]
        rows = w.lessons(pairs)
        self.assertEqual(len(rows), 6)
        for groups in rows:
            for group in groups:
                for uid, text, gold, real, wrong in group:
                    self.assertEqual(Counter(real), Counter(wrong))
                    self.assertNotEqual(real, wrong)
                    with self.assertRaises(ValueError):
                        w.calculation(uid, text, "bad")
                    if "logic" in uid:
                        lines = real.splitlines()
                        self.assertEqual(len(lines), 4)
                        target = "1" if "Exactly one " in text else "3"
                        self.assertEqual(
                            [s.split()[0] for s in lines if s[-1] == target], [gold]
                        )
                        for line in lines:
                            self.assertEqual(line.split()[1].count("1"), int(line[-1]))
                    else:
                        self.assertEqual(
                            "".join(s[-1] for s in real.splitlines()), gold
                        )
        for q in r.panels()["eval"]:
            with self.assertRaises(ValueError):
                w.calculation(q.uid, q.prompt, q.answer)

    def test_contrast_uses_first_differing_answer_after_work(self):
        from torch.nn import functional as F

        targets = [[17, 18, *w.BOUNDARY, 23, 28, 2], [16, *w.BOUNDARY, 23, 29, 2]]
        labels = torch.tensor([v for t in targets for v in t])
        logits = torch.randn(
            len(labels),
            6666,
            generator=torch.Generator().manual_seed(49),
            dtype=torch.float64,
            requires_grad=True,
        )
        loss = w.objective(logits, labels, targets)
        ce = F.cross_entropy(logits, labels, reduction="none")
        basic = (ce[:3].mean() + ce[3:6].mean() + ce[6:8].mean() + ce[8:].mean()) / 4
        expected = (
            basic
            + f.LAMBDA
            * (
                F.softplus(logits[4, 29] - logits[4, 28])
                + F.softplus(logits[9, 28] - logits[9, 29])
            )
            / 2
        )
        self.assertAlmostEqual(loss.item(), expected.item())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        for bad in [
            [2],
            [*w.BOUNDARY, 2],
            [*w.PILOT_BOUNDARY, 46, 2],
            [*w.BOUNDARY, *w.BOUNDARY, 7, 2],
        ]:
            with self.assertRaises(ValueError):
                w.split(bad)

    def test_generation_boundary_cannot_add_a_scored_prefix(self):
        from unittest.mock import Mock

        tok = Mock()
        tok.decode.side_effect = lambda ids, **opts: "".join(
            {6566: "Response", 1058: ":", 19: " word"}[v] for v in ids
        )
        local = w.LocalDecoder(tok)
        local.check([7, *w.BOUNDARY, 19, 2], "word")
        with self.assertRaises(ValueError):
            local.check([7, *w.PILOT_BOUNDARY, 19, 2], "word")
        self.assertEqual(
            w.split([7, *w.PILOT_BOUNDARY, 19, 2], boundary=w.PILOT_BOUNDARY),
            (4, [19, 2]),
        )

    def test_work_signatures_cannot_credit_a_forced_reply(self):
        sig = r.live.work_signature
        qs = r.panels()["eval"][:4]
        complete = sig([5, 35, 17, 22], "closed")
        empty = sig([35, 17], "closed")
        incorrect = sig([6, 35], "closed")
        self.assertEqual(complete, [1, w.digest([5])])
        self.assertIsNone(sig([5, 35], "limit"))
        data = {
            "rows": [
                {"uid": q.uid, "correct": True, "pred": q.answer, "done": True}
                for q in qs
            ],
            "calls": [[1, [[5, "closed"]] * 3 + [[5, "early"]]]],
            "work_signatures": [complete, empty, incorrect, None],
        }
        ref = {q.uid: [complete, incorrect] for q in qs}
        self.assertEqual(
            w.stats(qs, data, ref, "logic"), [4, 1, 1, 0, 1, 1, 1, 0, 0, 4]
        )
        data["rows"][0].update(pred="Response: " + qs[0].answer, correct=False)
        self.assertEqual(
            w.stats(qs, data, ref, "logic"), [4, 1, 1, 0, 1, 1, 0, 1, 1, 3]
        )
        data["work_signatures"][-1] = complete
        with self.assertRaises(ValueError):
            w.verify_signatures(data)

    def test_training_and_checks_in_queue(self):
        tasks = list(campaign.plan())
        self.assertEqual(tasks.count(w.job()), 1)
        for name in r.PROCESS:
            fit, trial = f.job(name), r.trial(name)
            self.assertEqual(tasks.count(fit), 1)
            self.assertLess(tasks.index(w.job()), tasks.index(fit))
            self.assertLess(tasks.index(fit), tasks.index(trial))
            self.assertIn(r.marker("teacher", "train"), fit.requires)
            self.assertNotIn(r.marker("teacher"), fit.requires)
            self.assertNotIn(w.REFERENCE, fit.requires)

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_three_contrast_reason_report as r

task = r.task


class ReasonTests(unittest.TestCase):
    def setUp(self):
        self.qs = task.panel.test(["J" + str(j) for j in range(24)])
        self.jobs = task.schedule(self.qs)

    def test_binding(self):
        self.assertEqual(len(self.jobs), 768)
        self.assertEqual(len({q.index for q in self.jobs}), 768)
        doc = {
            "rows": [[q.uid, str(q.index), 120, True, "closed"] for q in self.jobs],
            "seconds": [5] * 32,
        }
        self.assertEqual(
            [int(v[1]) for v in task.align(self.jobs, doc)], list(range(768))
        )
        doc["rows"][0][0] = self.jobs[-1].uid
        with self.assertRaises(ValueError):
            task.align(self.jobs, doc)
        with self.assertRaises(ValueError):
            task.schedule([self.qs[0]] * 768)
        with self.assertRaises(ValueError):
            task.generate(None, [self.jobs[0], *self.jobs[-23:]])
        with self.assertRaises(ValueError):
            task.validate(self.jobs, {"rows": [], "seconds": []}, True)

    def test_driver(self):
        class Tokenizer:
            def encode(self, t, **kw):
                return [13]

            def decode(self, ids, **kw):
                return "Response:" if ids == task.clock.PREFIX else "answer"

            def apply_chat_template(self, messages, **kw):
                self.messages = messages
                return "question"

        engine = SimpleNamespace(tok=Tokenizer())
        original = task.isolated(task.clock)
        first = task.clock.g.live.DIRECT
        batch = self.jobs[:24]
        with (
            patch.object(task, "isolated", return_value=original),
            patch.object(
                original, "sample", return_value=[([1], [13, 99, 2], True)] * 24
            ),
        ):
            result = task.generate(engine, batch)
        self.assertEqual(result[0], [batch[0].uid, "answer", 3, True, "closed"])
        self.assertEqual(engine.tok.messages[0]["content"], batch[0].system)
        self.assertEqual(engine.tok.messages[1]["content"], batch[-1].prompt)
        self.assertEqual(task.clock.g.live.DIRECT, first)
        self.assertIn(task.direct.REF, task.job().requires)

    def test_correlated_groups(self):
        mask = r.study.novel(self.qs)
        ref = set(range(768))
        hits = ref - {4, 5, 6, 20, 0}
        result = list(r.paired(self.qs, mask, ref, hits, ref))
        self.assertEqual(result[0][:9], ("Replies", 576, 572, 576, 572, 4, 0, 4, -4))
        self.assertEqual(result[1][:9], ("Groups", 144, 142, 144, 142, 2, 0, 2, -2))
        self.assertEqual(result[2][:9], ("Both orders", 72, 71, 72, 71, 1, 0, 1, -1))
        self.assertEqual(result, list(r.paired(self.qs, mask, ref, hits, ref)))
        self.assertEqual(r.interval(self.qs, mask, set(), mask), (144, 144, 144))
        with self.assertRaises(ValueError):
            list(r.paired(self.qs, mask - {4}, ref, ref, ref))

    def test_split(self):
        mask = set(range(768))
        rows = list(
            r.recovery(
                self.qs, mask, {1, 2, 3, 8}, {1, 2, 3, 4, 5}, {1, 2, 4}, {2, 3, 5, 8}
            )
        )
        self.assertEqual(
            [v[:7] for v in rows],
            [
                ("Shared", 3, 2, 1, 1, 1, 0),
                ("Recovered", 2, 1, 1, 1, 1, 0),
                ("Lost", 1, 1, 0, 1, 0, 1),
            ],
        )
        self.assertEqual(sum(v[1] for v in rows), 6)
        with self.assertRaises(ValueError):
            list(r.recovery(self.qs, mask, {768}, set(), set(), set()))

    def test_reporting(self):
        run = [[q.uid, "", 200, True, "closed"] for q in self.jobs]
        direct = [[q.uid, "", 12, True] for q in self.jobs]
        with (
            patch.object(task, "DEST", SimpleNamespace(exists=lambda: True)),
            patch.object(task, "checked", return_value=(run, 2)),
            patch.object(task.direct, "checked", return_value=direct),
            patch.object(r.m.data, "exam", return_value=self.qs),
            patch.object(r.study.fit, "CUTS", ()),
        ):
            lines = r.report()
        self.assertTrue(any("Unfamiliar wording" in line for line in lines))
        self.assertTrue(any("Both orders | 72 |" in line for line in lines))
        self.assertTrue(any("Both orders | 24 |" in line for line in lines))

import struct
import unittest

import dense_three_receipts_trial as t

q, fit = t.q, t.fit


class ReceiptTests(unittest.TestCase):
    def test_data(self):
        self.assertTrue(q.validate())
        self.assertEqual(len(q.training()), 200)
        self.assertEqual(len({v.target for v in q.panel(q.FRESH)}), 96)
        for split in q.ALL:
            rows = q.panel(split)
            self.assertEqual(len(rows), q.SIZES[split] * 8)
            for v in rows:
                self.assertTrue(
                    v.target.isascii() and v.target.isdigit() and len(v.target) == 3
                )
                if v.kind == q.CALL:
                    self.assertNotIn(v.reading, v.prompt[1])

    def test_action_required(self):
        rows = q.panel(q.FRESH)
        first = [(v.key or v.target, 4, True) for v in rows]
        replies = [(v.target, 4, True) for v in rows if v.kind == q.CALL]
        self.assertEqual(len(q.advance(rows, first)), 48)
        self.assertEqual(
            sum(right for _, right in q.score(rows, first, replies).values()), 192
        )
        first[3] = (rows[3].target, 4, True)
        self.assertEqual(len(q.advance(rows, first)), 47)
        self.assertEqual(
            q.score(rows, first, replies[1:])[q.CALL, 0, 0], (False, False)
        )
        with self.assertRaises(ValueError):
            q.score(rows, first, replies)
        with self.assertRaises(ValueError):
            q.score(rows, first, [])
        first[3] = (rows[3].key, 24, False)
        self.assertEqual(len(q.advance(rows, first)), 47)
        self.assertFalse(q.hit(("123.", 4, True), "123"))

    def test_rank(self):
        import numpy as np

        rng = np.random.default_rng(32)
        x = rng.standard_normal((200, 32))
        y = (
            x
            + rng.standard_normal(32)
            + x @ rng.standard_normal((32, 3)) @ rng.standard_normal((3, 32))
        )
        w, b, d = fit.mapping(x, y, 3)
        predicted = x + (x @ w[:, :-1].T + w[:, -1]) @ b + d
        self.assertLess(np.linalg.norm(y - predicted) / np.linalg.norm(y - x), 0.001)
        with self.assertRaises(ValueError):
            fit.mapping(x, y, 35)

    def test_blinding(self):
        import numpy as np

        raw = struct.pack("<i", t.b.RANK) + bytes(t.fit.SIZE - 4)
        x = np.ones((4, t.n.D))
        np.testing.assert_array_equal(fit.apply(raw, x), x)
        with self.assertRaises(ValueError):
            fit.apply(raw[:-1], x)
        text = t.b.program(t.n.runner.TOOLS)
        self.assertIn("i<vocab", text)
        self.assertNotIn("Action decode", text)
        with self.assertRaises(ValueError):
            t.trace.execute(None, None, [], "plain", ["123"])
        self.assertEqual(t.variant(t.SWAP), t.z.FULL)
        self.assertEqual(t.variant(fit.FULL), t.z.EDGE)

    def test_jobs(self):
        jobs = list(t.jobs())
        self.assertEqual(len(jobs), 14)
        self.assertEqual(len({x.key for x in jobs}), 14)
        self.assertEqual(len({x.marker for x in jobs}), 14)
        self.assertEqual(jobs[-1].key, "receipts-open-teacher")
        self.assertEqual(jobs[-2].key, "receipts-open-preview")
        self.assertEqual(jobs[-3].marker, t.marker(t.GPU, t.RESTORE))
        self.assertEqual(jobs[2].command[-1], "--open-receipts")
        self.assertEqual(t.mode(t.RESTORE), t.mode(t.LONG))

    def test_adapter_control(self):
        import dense_three_receipts_disconnect as w

        program = w.program(t.n.runner.TOOLS)
        self.assertIn('mode=="off" || llama_set_adapters_lora(ctx,', program)
        self.assertIn('mode!="plain" && mode!="off"', program)
        jobs = list(w.jobs())
        self.assertEqual(len(jobs), 3)
        for model, job in zip(reversed(t.n.MODELS), jobs[1:], strict=True):
            stage = w.stage(model)
            self.assertEqual(job.marker, stage.marker(t.GPU, w.RESTORE))
            self.assertIn(t.marker(t.GPU, t.RESTORE), job.requires)
            self.assertEqual(
                [stage.mode(a) for a in w.ORDER], ["plain", "off", "plain"]
            )
            self.assertEqual({stage.variant(a) for a in w.ORDER}, {t.z.FULL})
            self.assertNotEqual(
                stage.marker(t.GPU, w.RESTORE), t.marker(t.GPU, t.RESTORE)
            )
        with self.assertRaises(ValueError):
            w.stage("unknown")

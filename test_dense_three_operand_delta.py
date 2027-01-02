import struct
import unittest
from itertools import pairwise

import dense_three_operand_trial as t

e, f, c, panel = t.e, t.f, t.c, t.panel


class OperandControls(unittest.TestCase):
    def test_no_training_reuse(self):
        self.assertTrue(panel.validate())
        self.assertEqual(len(t.prompts()), 768)
        previous = {
            panel.tiles.quantities(v)
            for s in (t.p.TRAIN, *t.p.TEST)
            for v in panel.tiles.math_items(s)
        }
        previous.update(panel.tiles.rows())
        for s in (panel.TRAIN, *e.NUMERIC):
            rows = panel.data()[s]
            self.assertTrue(previous.isdisjoint(rows))
            previous.update(rows)
            panel.verify(rows, s == panel.TRAIN)
            with self.assertRaises(ValueError):
                panel.verify(rows[:-1], s == panel.TRAIN)

    def test_controls(self):
        for split in e.NUMERIC:
            labels = list(map(panel.outcomes, panel.data()[split]))
            self.assertEqual(e.tally(split, labels), [384, 64, 128, 0, 0, 0])
            self.assertEqual(e.tally(split, ["YES"] * 384), [192, 0, 64, 0, 0, 0])
            self.assertEqual(e.tally(split, ["X"] * 384), [0, 0, 0, 0, 0, 384])
            for i in range(4):
                self.assertEqual(e.tally(split, labels, i), [96, 16, 32, 0, 0, 0])
                self.assertEqual(e.tally(split, ["YES", "NO"] * 192, i)[3], 32)

    def test_complete_groups(self):
        from dense_three_operand_report import perfect

        for split in e.NUMERIC:
            labels = list(map(panel.outcomes, panel.data()[split]))
            self.assertEqual(perfect(split, labels), (64, 16, 16, 16, 16, 16))
            labels[4] = "X"
            self.assertEqual(perfect(split, labels), (63, 15, 16, 16, 16, 15))
            labels[6] = "X"
            self.assertEqual(perfect(split, labels), (62, 15, 15, 16, 16, 15))

    def test_crossover(self):
        import re

        import dense_three_operand_wording as w

        self.assertTrue(w.validate())
        for s in w.TEST:
            for (system, prompt), values in zip(
                w.requests(s), panel.data()[s], strict=True
            ):
                self.assertEqual(tuple(map(int, re.findall(r"\d+", prompt))), values)
                self.assertEqual(system, panel.wording(s, values)[0])
                self.assertNotEqual(prompt, panel.wording(s, values)[1])
            self.assertNotEqual(w.replay().marker(s), e.marker(s))
            self.assertNotEqual(w.capture().marker(s), e.cap.marker(s))

    def test_guards(self):
        import numpy as np

        rng = np.random.default_rng(3)
        z = rng.standard_normal((20, 64))
        g = rng.standard_normal((12, 64))
        r = rng.standard_normal(20)
        full = f.solve(z, g, r, False)
        protected = f.solve(z, g, r, True)
        self.assertGreater(np.linalg.norm(g @ full), 0.1)
        self.assertLess(np.linalg.norm(g @ protected), 1e-8)
        self.assertLess(np.linalg.norm(z @ protected - r), np.linalg.norm(r))
        with self.assertRaises(ValueError):
            f.solve(z, g[:, :12], r, True)

    def test_causal_sort(self):
        import numpy as np

        x = np.zeros((16, t.n.D))
        x[1::2, : f.SPARSE] = 1
        x[1::8, f.SPARSE] = 100
        a, b = f.subsets(x, np.ones(t.n.D))
        self.assertEqual(a, list(range(f.SPARSE)))
        self.assertEqual(len(set(b)), f.SPARSE)
        self.assertNotEqual(a, b)
        self.assertEqual(f.subsets(x, np.ones(t.n.D)), (a, b))

    def test_direction_guard(self):
        original = bytes(t.n.HEAD)
        edit = bytearray(original)
        struct.pack_into("<f", edit, 4, 1)
        with self.assertRaises(ValueError):
            f.inspect(original, edit, [0])
        struct.pack_into("<f", edit, 4 + 4 * (t.n.D + 1), -1)
        f.inspect(original, edit, [0])
        with self.assertRaises(ValueError):
            f.inspect(original, edit, [1])
        edit[-1] = 2
        with self.assertRaises(ValueError):
            f.inspect(original, edit, [0])

    def test_followup_scope(self):
        for split in t.p.TEST:
            s = e.play(split, [("YES", 1, True)] * 384)
            self.assertEqual(len(s[1]), 288)
            self.assertEqual(s[2], [])
            with self.assertRaises(ValueError):
                e.play(split, [("YES", 1, True)] * 383)

    def test_schedule(self):
        tasks = list(t.jobs()) + [t.teacher_job()]
        self.assertEqual(len({v.marker for v in tasks}), 12)
        for a, b in pairwise(tasks[1:]):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(tasks[3].command[-1], "--operand-eval")
        self.assertEqual(tasks[-2].command[-1], f.RESTORE)
        self.assertEqual(t.p.ACTIONS[:2], ("YES", "NO"))

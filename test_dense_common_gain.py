import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dense_blend_origin_report as origin
import dense_blend_teacher as teacher
import dense_context_report as report

x, g, t = report.x, report.g, report.t


class TestGain(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(
            [
                origin.classify(a, b)
                for a, b in [(0, 0), (0, 1), (1, 0), (1, 1), (None, 0)]
            ],
            ["first", "held", "held", "second", "unseen"],
        )
        with self.assertRaises(ValueError):
            origin.classify(3, 1)

    def test_spectator_control(self):
        import numpy as np

        rng = np.random.default_rng(385)
        features = rng.normal(size=(512, 41))
        heads = rng.normal(size=(4, 41))
        winners = rng.normal(size=(384, 41))
        mat = g.constraints(features, heads, winners)
        self.assertEqual(mat.shape, (1248, 41))
        d = g.direction(features[384:], heads)
        effects = features[384:] @ (heads[2] - heads[[0, 1, 3]].mean(0))
        missing, present = g.pairs(128)
        self.assertAlmostEqual(d.sum(), (effects[missing] - effects[present]).mean())
        with self.assertRaises(ValueError):
            g.constraints(features[:-1], heads, winners)
        self.assertFalse(set(g.shared()) & set(range(1024, 1280)))

    def test_null(self):
        import numpy as np

        rng = np.random.default_rng(75123)
        a = rng.normal(size=(12, 64))
        a[-1] = a[0]
        d = rng.normal(size=64)
        edits, rank = g.fit(d, a)
        self.assertEqual(rank, 11)
        self.assertLess(abs(a @ edits[1:].T).max(), 1e-10)
        self.assertGreater(d @ edits[1], 0)
        self.assertLessEqual(abs(edits).max(), 0.500001)
        np.testing.assert_allclose(
            np.linalg.norm(edits, axis=1), np.linalg.norm(edits[0])
        )
        with self.assertRaises(ValueError):
            g.fit(a[0], a)

    def test_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Path(tmp) / "base"
            d = Path(tmp) / "new"
            s.write_bytes(b"hello world")
            g.export(s, d, 2, b"ll", b"xx")
            self.assertEqual(s.read_bytes(), b"hello world")
            self.assertEqual(d.read_bytes(), b"hexxo world")
            with self.assertRaises(ValueError):
                g.export(s, d, 3, b"ll", b"xx")

    def test_gain_gate(self):
        a = g.tab.ACTIONS
        gold = [
            a[k] for k in ("YES", "YES", "FACT", "YES", "WEB", "FACT", "WEB", "NO")
        ] * 8
        winners = [0] * 192 + gold
        broken = winners.copy()
        broken[194] = a["NO"]
        summary = g.scores(
            {g.BASE: broken, "raw": broken, "protected": winners, "permuted": broken},
            gold,
        )
        self.assertTrue(g.passes(summary))
        self.assertEqual(summary["protected"], [0, 1, 64, 0, 1, 8, 16])
        summary["protected"][3] = 1
        self.assertFalse(g.passes(summary))

    def test_bounded_worker(self):
        keep = teacher.d
        from campaign import Work

        job = Work(
            "teacher",
            keep.TEACHER,
            ("./vllm-run", "memory_watch.py", keep.FILE.name, "teacher"),
        )
        self.assertEqual(teacher.bounded(job).command[:2], job.command[:2])
        with self.assertRaises(ValueError):
            teacher.bounded(Work("invalid", keep.FROZEN, job.command))
        self.assertLess(teacher.FRACTION, 0.695)

    def test_context_job_order(self):
        jobs = list(t.jobs())
        self.assertEqual(len(jobs), 9)
        for left, right in itertools.pairwise(jobs):
            self.assertIn(left.marker, right.requires)
        self.assertIn("memory_watch.py", jobs[-1].command)


class TestFactorial(unittest.TestCase):
    def test_both_signs(self):
        cases = list(x.puzzles())
        self.assertEqual(len({q["user"] for q, _ in cases}), 384)

        def fake(question):
            j = x.LETTERS.index(question["gold"])
            logits = [0] * 8 + [x.CODES[j], 10]
            logits[j] = 10
            return logits

        rows = [fake(q) for q, _ in cases]
        self.assertEqual(report.logic(cases, rows), [192, 48, 0, 384, 48, 384, 48])
        self.assertEqual(report.logic(cases, [rows[0]] * 384)[1], 0)

    def test_cards(self):
        panel = list(x.cards())
        rows = []
        for q, _ in panel:
            token = g.tab.ACTIONS[q["gold"]]
            row = [0] * 8 + [token, 5]
            row[x.TARGETS.index(token)] = 5
            rows.append(row)
        for obs in (False, True):
            self.assertEqual(
                report.cards(panel, rows, obs), [96, 192, 96, 96, 96, "10.000", "0.000"]
            )
        with self.assertRaises(ValueError):
            report.cards(panel, rows[:-1], True)

    def test_trace(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(t, "N", 2),
            patch.object(t, "REPLAYS", (1,)),
            patch.object(t, "stride", return_value=40),
        ):
            path = Path(root) / "x"
            a = t.REC.pack(*([0] * 8 + [1349, 0]))
            b = t.REC.pack(*([0] * 8 + [1398, 0]))
            path.write_bytes(a + b + b)
            self.assertEqual(len(t.decode(path, t.DRIFT)), 2)
            path.write_bytes(a + b + a)
            with self.assertRaises(ValueError):
                t.decode(path, t.DRIFT)


class TestChangedClues(unittest.TestCase):
    def test_conditional_choice(self):
        from dense_value_draw_report import pair_truth

        names = list("ABCD")
        rest = [(True, set("A")), (False, set("ACD")), (False, set("CD"))]
        a = (names, [2, 1, 4, 3], [*rest, (False, set("AC"))])
        b = (names, [1, 2, 3, 4], [*rest, (True, set("AC"))])
        self.assertEqual(pair_truth(a, b, 2, 3), ((False, False), (True, True), 1.0))
        self.assertEqual(pair_truth(a, b, 1, 0), ((False, False), (False, False), 0.0))
        self.assertEqual(pair_truth(a, b, 1, 1), ((False, False), None, 0.0))
        with self.assertRaises(ValueError):
            pair_truth(a, a, 2, 3)

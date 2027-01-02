import struct
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import dense_three_mobile_report as r

f, c, p, z = r.fit, r.cap, r.panel, r.z


class MobileTests(TestCase):
    def setUp(self):
        self.qs = p.examples([[f"N{i}W{j}" for j in range(3)] for i in range(36)])

    def test_panel(self):
        self.assertEqual(len(self.qs), 384)
        for i, q in enumerate(self.qs):
            self.assertEqual(q["gold"], self.qs[i ^ 4]["gold"])
            self.assertEqual(q["gold"], self.qs[i ^ 8]["gold"])
            self.assertNotEqual(q["gold"].split()[0], self.qs[i ^ 2]["gold"].split()[0])
        changed = [dict(q) for q in self.qs]
        changed[0]["user"] += "extra"
        self.assertRaises(ValueError, p.validate, changed)

    def test_teachers(self):
        isolated = p.isolated(p)
        with patch.object(isolated, "panel", return_value=self.qs):
            self.assertEqual(len(isolated.prompts()), 384)
            self.assertRaises(ValueError, isolated.queries, True)

    def test_cue(self):
        q = {"user": "Check not greater than 4.9?", "word": 1, "side": 1}
        seq = [0, 2, 1605, 7607, 2224, 1032, 9]
        marks = f.annotations([seq], [q], [6])
        self.assertEqual(marks, [(2, 3)])
        seq[2] = 0
        self.assertRaises(ValueError, f.annotations, [seq], [q], [6])

    def test_axes(self):
        y = f.axes([(0, -1), (3, 4)], [-0.8, -0.7])
        self.assertEqual(y[0, 0, 0], -0.8)
        self.assertEqual(y[1, 3, 0], 0.7)
        self.assertEqual(y[1, 4, 1], 1)
        self.assertEqual(np.count_nonzero(y), 3)
        self.assertRaises(ValueError, f.axes, [(1, 1)], [1])

    def test_conditioned_selection(self):
        rng = np.random.default_rng(12)
        a = rng.normal(size=(60, 5, 6))
        a[:, :, 1] = a[:, :, 0]
        y = a[:, :, [0, 4]]
        np.testing.assert_array_equal(f.select(a, y, 2), [0, 4])
        self.assertRaises(ValueError, f.select, a, y, 7)
        a[0, 0, 0] = np.nan
        self.assertRaises(ValueError, f.select, a, y)

    def test_position_invariance_and_controls(self):
        x = np.zeros((4, 2, 5, 176))
        w = np.zeros((2, 177))
        w[0, 1] = w[1, 2] = 1
        x[0, 0, 1, 1] = x[1, 0, 4, 1] = x[2, 0, 3, 1] = 1
        x[2, 0, 4, 2] = 1
        x[3, 1, 1, 1] = 1
        tail = f.encode(f.EARLY, w)
        for a, target in (
            (f.EARLY, [1, 1, -1, 0]),
            (f.SWAP, [0, 0, 0, 1]),
            (f.CLAMP, [1, 1, 1, 0]),
        ):
            np.testing.assert_array_equal(f.predict(a, x, tail, np.full(4, 6)), target)
        np.testing.assert_array_equal(
            f.predict(f.EARLY, x, tail, np.full(4, 2)), [1, 0, 0, 0]
        )

    def test_sparse_layout(self):
        raw = bytearray(f.previous.SIZE)
        struct.pack_into("<i", raw, f.previous.POLICY, 36)
        ids = np.arange(0, 96, 2)
        w = np.zeros((2, 49))
        w[0, 1] = 1
        tail = f.encode(f.SORTED, w, ids)
        changed = f.install(bytes(raw), f.SORTED, tail)
        self.assertEqual(len(changed), len(raw) - 1628)
        x = np.zeros((1, 2, 5, 176))
        x[0, 0, 3, 2] = 1
        self.assertEqual(f.predict(f.SORTED, x, tail, np.asarray([10]))[0], 1)
        self.assertRaises(ValueError, f.install, bytes(raw), f.SORTED, tail[:-1])
        self.assertRaises(ValueError, f.encode, f.SORTED, w, ids[::-1])
        self.assertRaises(
            ValueError, f.install, bytes(raw), f.SORTED, b"\0" * len(tail)
        )

    def test_direction_scoring(self):
        self.assertEqual(r.audit.tally([1, 1, -1, -1] * 96), [384, 96, 96, 96, 96, 96])
        self.assertEqual(r.audit.tally([-1] * 384), [192, 0, 48, 48, 48, 48])
        self.assertRaises(ValueError, r.audit.tally, [0] * 383)

    def test_frozen_branches(self):
        yes, no = ([57445, 2], "YES"), ([14089, 2], "NO")
        b = {a: ([yes], 1, 1) for a in f.ORDER}
        signs = {a: [1] for a in f.ORDER}
        b[f.EARLY] = ([no], 1, 1)
        capture = [(3, 5, 2, 2, 1, 1, 1, 3, b"")]
        self.assertRaises(ValueError, z.verify_replies, b, signs, capture)
        signs[f.EARLY] = [-1]
        self.assertEqual(z.verify_replies(b, signs, capture), {f.EARLY: 1})
        b[f.LATE] = ([([57445, 56, 2], "YES X")], 1, 1)
        self.assertRaises(ValueError, z.verify_replies, b, signs, capture)

    def test_wrong_measurement_precedes_wrong_direction(self):
        seq = [
            1052,
            1046,
            1054,
            0,
            1052,
            1046,
            1056,
            0,
            1050,
            1048,
            1049,
            0,
            1055,
            1046,
            1049,
        ]
        q = {"side": 0, "gold": "YES 201 7.1"}
        capture = (0, 4, 8, 2, -1, 1, -1, 0, b"")
        counts, errors = r.positions([q], [capture], [seq], [-1], (set(), set()))
        self.assertEqual(counts[1], [1, 0, 1, 0])
        self.assertEqual(errors, [0, 0, 0, 1, 0, 0])

    def test_bootstrap(self):
        self.assertEqual(r.subjects(self.qs, set(), set(range(384))), (384, 384, 384))
        self.assertRaises(ValueError, r.subjects, self.qs[:-1], set(), set())

    def test_report_tables(self):
        allok = set(range(384))
        scores = {
            "direct": (allok, allok),
            f.BASE: (set(), set()),
            f.EARLY: (allok, allok),
        }
        rows = r.evaluation(self.qs, scores)
        self.assertIn("| early | 384 | 384 | 192 | 192 | 96 | 96 |", rows)
        self.assertIn(
            "| early | direct | 384 | 384 | 384 | 0 | 0 | 384 | 0 | 384 |", rows
        )

    def test_runtime(self):
        for k in z.runner.parent.KINDS:
            src = z.runner.program(k)
            self.assertIn("cache[timing==42 ? 1 : 0]", src)
            self.assertIn("neg>0.5 && timing!=44", src)
            self.assertIn("subset[j]<span", src)
        self.assertIn("rows==1544", c.program(c.RUNNER.TOOLS))

    def test_schedule(self):
        tasks = [
            *p.jobs(),
            *c.jobs(),
            *z.runner.jobs(),
            f.job(),
            r.audit.job(),
            z.held_job(),
            *z.jobs(z.LOGIC),
            *z.jobs(z.TOOLS),
        ]
        self.assertEqual(len(tasks), 29)
        self.assertEqual(len({j.marker for j in tasks}), 29)
        self.assertEqual(len({j.key for j in tasks}), 29)
        for panel in z.PANELS:
            jobs = list(z.jobs(panel))
            self.assertIn(jobs[-2].marker, jobs[-1].requires)
            self.assertIn(f.READY, jobs[0].requires)

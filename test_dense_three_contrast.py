import struct
import unittest

import numpy as np

import dense_three_contrast_report as r

m = r.m
f = r.f
fit = r.fit


class ContrastTests(unittest.TestCase):
    def test_design(self):
        train = m.data.training(["C" + str(i) for i in range(24)])
        test = m.data.test(["T" + str(i) for i in range(24)])
        self.assertEqual(len(train), 768)
        self.assertEqual(len(test), 768)
        self.assertEqual({q["word"] for q in train}, set(range(8)))
        self.assertFalse({q["user"] for q in train} & {q["user"] for q in test})
        self.assertFalse(
            {x for v in m.data.TRAIN for x in v}
            & {x for v in m.data.TEST[1:] for x in v}
        )
        for i, q in enumerate(train):
            self.assertEqual(q["side"], i // 2 % 2)
            self.assertEqual(q["above"], i % 2)
            self.assertEqual(
                q["user"].splitlines()[0], train[i ^ 1]["user"].splitlines()[0]
            )
            self.assertEqual(
                q["user"].splitlines()[1:], train[i ^ 2]["user"].splitlines()[1:]
            )
            self.assertEqual(
                fit.teacher.intent(q, "decreasing"),
                fit.teacher.intent(train[i ^ 1], "decreasing"),
            )
            self.assertEqual(
                len(fit.teacher.intent(q, "increasing")["user"].splitlines()), 2
            )
        mask = r.novel(test)
        self.assertEqual(len(mask), 144)
        gold = set(range(768))
        before, after = gold - {4, 0}, gold - {36, 37, 1}
        self.assertEqual(
            r.comparison(mask, before, after, gold),
            (143, 144, 143, 1, 1, 1, 1, 1, 1, 22, 1, 71),
        )
        self.assertEqual(r.comparison(mask, gold, gold, gold)[-1], 72)
        with self.assertRaises(ValueError):
            r.novel(test[::-1])

    def test_teacher_contrasts(self):
        qs = [{"side": i // 2 % 2, "word": i // 4} for i in range(8)]

        def scores(x):
            return [[0] * 4 + [min(n, 0), min(-n, 0)] for n in x]

        vals = [0, 8, 8, 0] * 2
        t = fit.targets(qs, scores([-v for v in vals]) + scores(vals))
        gold = np.array([1, 1, -1, -1] * 2)
        np.testing.assert_array_equal(t[fit.LABELS], gold)
        np.testing.assert_allclose(t[fit.INTENT], gold * np.tanh(2))
        np.testing.assert_allclose(t[fit.DIRECT], -t[fit.INTENT])
        np.testing.assert_allclose(
            t[fit.SWAP], t[fit.INTENT] * np.array([1] * 4 + [-1] * 4)
        )
        np.testing.assert_allclose(fit.contrast(np.array([0.0, 2.0, 0.0, 2.0])), 0)
        x = np.column_stack((gold, np.ones(8)))
        w = fit.solve(x, t[fit.INTENT])
        np.testing.assert_array_equal(np.sign(x @ w[:-1] + w[-1]), gold)
        with self.assertRaises(ValueError):
            fit.contrast(np.array([0, np.nan, 0, 0]))
        with self.assertRaises(ValueError):
            fit.targets(qs, scores(vals))

    def test_export(self):
        raw = bytearray(868288)
        p = f.f.POLICY
        struct.pack_into("<i", raw, p, 33)
        rows = {a: struct.pack("<f", 1.0) * fit.dimensions(a) for a in f.EDITS}
        files = f.install(bytes(raw), rows)
        for a, b in files.items():
            size = 177 if a == fit.WORD else 529
            self.assertEqual(len(b), len(raw) - 116 + 4 * size)
            self.assertEqual(b[:p], raw[:p])
            self.assertEqual(b[p + 4 : -size * 4], raw[p + 4 : -116])
            self.assertEqual(b[-size * 4 :], rows[a])
            self.assertEqual(
                struct.unpack_from("<i", b, p)[0], 37 if a == fit.WORD else 36
            )
        with self.assertRaises(ValueError):
            f.install(bytes(raw), {**rows, fit.WORD: rows[fit.INTENT]})
        for kind in f.KINDS:
            src = f.program(kind)
            self.assertEqual(src.count(f.DIRECTION), 1)
            self.assertEqual(src.count(fit.cap.FEATURES), 1)

    def test_chain(self):
        for c in fit.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 17)
            self.assertIn(fit.teacher.REF, jobs[0].requires)
            self.assertIn(f.marker(c), jobs[0].requires)
            self.assertEqual(jobs[6].marker, m.trial.marker(c))
            self.assertEqual(jobs[13].marker, m.sessions.engine.marker(c))
            self.assertEqual(m.trial.trial.inputs, m.inputs)
            self.assertEqual(f.head(c, f.BASE), f.head(c, f.RESET))
            for i in (3, 6, 13, 14, 15, 16):
                self.assertIn(jobs[i].marker, set(r.milestones()))
            self.assertTrue(all(j.key.startswith("condition-rule-") for j in jobs))
            self.assertNotEqual(m.PANEL, m.parent.PANEL)

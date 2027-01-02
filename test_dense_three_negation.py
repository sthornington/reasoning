import struct
import unittest
from unittest.mock import patch

import numpy as np

import dense_three_negation_report as r

m, f, fit = r.m, r.f, r.fit


class NegationTests(unittest.TestCase):
    def setUp(self):
        self.qs = m.data.examples(["J" + str(i) for i in range(24)])

    def test_negation_pairs(self):
        m.data.matches(self.qs)
        for i, q in enumerate(self.qs):
            self.assertEqual(q["gold"].split()[1:], self.qs[i ^ 6]["gold"].split()[1:])
            self.assertNotEqual(q["gold"].split()[0], self.qs[i ^ 6]["gold"].split()[0])
        self.qs[2]["user"] = self.qs[6]["user"]
        with self.assertRaises(ValueError):
            m.data.matches(self.qs)

    def test_controls(self):
        qs = m.data.prior.training(["Q" + str(i) for i in range(24)])
        gap = [0, 1, 1, 0] * 384
        gold, t = fit.targets(qs, [[0] * 4 + [x, 0] for x in gap])
        for a in (fit.FACTOR, fit.ARBITRARY):
            np.testing.assert_array_equal(np.prod(t[a], axis=1), gold)
        self.assertFalse(np.array_equal(t[fit.ARBITRARY], t[fit.FACTOR]))
        for s in (-1, 1):
            mask = gold == s
            self.assertEqual(
                t[fit.ARBITRARY][mask, 1].sum(), t[fit.FACTOR][mask, 1].sum()
            )
        np.testing.assert_allclose(
            np.prod(t[fit.TEACHER], axis=1), gold * np.tanh(0.25)
        )

    def test_installation(self):
        x = np.random.default_rng(30).normal(size=(24, 528))
        targets = {a: x[:, [2, 4]] for a in fit.METHODS[:3]}
        models = fit.fit(x, targets)
        rows = {a: fit.encode(*v) for a, v in models.items()}
        raw = bytearray(870288)
        p = f.f.POLICY
        struct.pack_into("<i", raw, p, 36)
        heads = f.install(bytes(raw), rows)
        for a, (ids, w) in models.items():
            small = a in fit.SMALL
            n = 488 if small else 4232
            self.assertEqual(len(heads[a]), len(raw) - 2116 + n)
            self.assertEqual(heads[a][:p], raw[:p])
            self.assertEqual(heads[a][p + 4 : -n], raw[p + 4 : -2116])
            self.assertEqual(heads[a][-n:], rows[a])
            pred = (x[:, ids] if small else x) @ w[:, :-1].T + w[:, -1]
            np.testing.assert_allclose(fit.evaluate(a, rows[a], x), pred)
        for a in (f.POS, f.NEG):
            self.assertEqual(heads[f.BOTH][p + 4 :], heads[a][p + 4 :])
        with self.assertRaises(ValueError):
            fit.decode(fit.RANKED, bytes(96) + rows[fit.RANKED][96:])
        for kind in f.KINDS:
            src = f.program(kind)
            self.assertEqual(src.count(f.DIRECTION), 1)
            self.assertEqual(src.count(f.READ), 1)

    def test_grouping(self):
        full = set(range(768))
        self.assertEqual(
            r.measures(full, full), (384, 384, 384, 384, 384, 384, 96, 48, 48, 48)
        )
        partial = full - {0, 6, 16}
        self.assertEqual(
            r.measures(full, partial), (384, 384, 384, 382, 383, 382, 94, 46, 48, 47)
        )
        self.assertEqual(r.clamp(full, partial), [0, 2, 0, 1])
        measures = list(r.paired(self.qs, full, full, partial))
        self.assertEqual([x[8] for x in measures], [-3, -2, -2, -1])
        with self.assertRaises(ValueError):
            r.units({768})

    def test_exchanges(self):
        gold = np.tile([1.0, 1.0, -1.0, -1.0], 24)
        neg = np.column_stack((np.ones(96), gold))
        for k in (1, 2, 3, 4):
            self.assertEqual(r.sorting.swaps(k, neg, gold), [96, 24, 24])
            self.assertEqual(r.sorting.swaps(k, neg[:, ::-1], gold), [96, 24, 0])
        for k in (0, 6, 7):
            self.assertEqual(r.sorting.swaps(k, neg, gold), [96, 24, 0])
            self.assertEqual(r.sorting.swaps(k, neg[:, ::-1], gold), [96, 24, 24])
        self.assertEqual(r.sorting.swaps(5, neg, gold), [96, 24, 0])
        neg[0, 1] = 0
        self.assertEqual(r.sorting.swaps(2, neg, gold), [95, 23, 23])
        bad = gold.copy()
        bad[0] = -1
        with self.assertRaises(ValueError):
            r.sorting.swaps(2, neg, bad)

    def test_stability_folds(self):
        rng = np.random.default_rng(912)
        x = rng.normal(size=(70, 64))
        t = x[:, [2, 7]]
        words = np.repeat(np.arange(7), 10)
        ids = r.sorting.stable(x, t, words)
        self.assertEqual(len(set(ids)), fit.K)
        np.testing.assert_array_equal(ids, r.sorting.stable(x, t, words))
        with self.assertRaises(ValueError):
            r.sorting.stable(x, t, words % 6)
        self.assertEqual(r.sort_counts([[96, 24, 24]] * 8), [768, 192, 96, 72])

    def test_budgets(self):
        jobs = r.teacher.reasoning.schedule(self.qs)[:24]
        direct = {
            "rows": [[q.uid, "", 24, False, "direct"] for q in jobs],
            "seconds": [0.1],
        }
        r.teacher.validate(jobs, direct, False, True)
        with self.assertRaises(ValueError):
            r.teacher.validate(jobs, direct, True, True)
        direct["rows"][2][2] = 25
        with self.assertRaises(ValueError):
            r.teacher.validate(jobs, direct, False, True)
        direct["rows"][2][2] = 24
        direct["rows"][0][0] = jobs[1].uid
        with self.assertRaises(ValueError):
            r.teacher.validate(jobs, direct, False, True)

    def test_dependencies(self):
        for c in fit.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 21)
            self.assertEqual(jobs[8].marker, m.trial.marker(c))
            self.assertEqual(jobs[17].marker, m.sessions.engine.marker(c))
            self.assertIn(m.data.READY, jobs[0].requires)
            self.assertIn(m.old.sessions.engine.marker(c), jobs[9].requires)
            for a in f.ORDER:
                self.assertEqual(m.trial.stage(c).gain.head(a), f.head(c, a))
        self.assertEqual(m.sessions.fit.old.ROUTE, f.BASE)
        self.assertEqual(f.head(fit.CUTS[0], f.BASE), f.head(fit.CUTS[0], f.RESET))

    def test_report(self):
        raw = [[str(i), q["gold"], 10, True, "closed"] for i, q in enumerate(self.qs)]
        with (
            patch.object(r.teacher, "checked", return_value=(raw, 5.0)),
            patch.object(r.teacher, "SHORT") as a,
            patch.object(r.teacher, "LONG") as b,
            patch.object(fit, "CUTS", ()),
            patch.object(m.data, "exam", return_value=self.qs),
        ):
            a.exists.return_value = b.exists.return_value = True
            text = "\n".join(r.report())
        self.assertIn("| 120B | direct | 384 | 384 |", text)
        self.assertIn("| 120B | deliberating | 384 | 384 |", text)

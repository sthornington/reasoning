"""Checks of paired directions and the cost of restoring selected branch pairs."""

from unittest import TestCase

import numpy as np

import dense_scale_band_trial as t

b = t.d
p = b.curve


class Budget(TestCase):
    def test_both_directions(self):
        from dense_switch import CODES, Case

        qs = []
        for code, labels in CODES.items():
            for rule in (0, 1):
                for side in (0, 1):
                    qs.append(
                        Case(
                            str(len(qs)),
                            "same",
                            "test",
                            side,
                            rule,
                            code,
                            "",
                            labels[rule ^ side],
                        )
                    )
        answers = [(q.uid, q.answer, 1, True, 0) for q in qs]
        measure = t.reference.premise_results
        self.assertEqual(measure(qs, answers), ([0, 0, 6, 0], [2, 2, 2, 1, 3]))
        answers[0] = ("0", "YES", 1, False, 0)
        self.assertEqual(measure(qs, answers), ([1, 0, 5, 0], [1, 2, 2, 1, 2]))

    def test_projection(self):
        ref = np.array([1, 0])
        for scale in (-2.0, 1.0, 0.5):
            self.assertEqual(p.metrics(ref, scale * ref), [scale, abs(scale)])
        self.assertEqual(p.metrics(ref, ref[::-1]), [0.0, 1.0])
        for case in (ref * 0, ref * np.nan):
            self.assertRaises(ValueError, p.metrics, ref, case)
            self.assertRaises(ValueError, p.metrics, case, ref)

    def test_removal(self):
        rng = np.random.default_rng(52)
        inputs = rng.normal(size=(32, 20))
        gram = inputs.T @ inputs
        start = inputs[:, [0, 5, 6]].sum(axis=1)
        updated = start + inputs[:, 8]
        self.assertAlmostEqual(
            b.marginal(gram, [5, 6], 8), updated @ updated - start @ start
        )

    def test_equal_budgets(self):
        adapted = {0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 20, 22}
        matrices = {k: np.eye(20) for k in b.SITES}
        removed = b.select(matrices, adapted)
        self.assertRaises(ValueError, b.select, matrices, set())
        self.assertEqual(len(removed), 17)
        for value in (True, False):
            self.assertEqual(
                sum(len(a) for k, a in removed.items() if (int(k) in adapted) == value),
                14,
            )
        layouts = [b.layout(m, removed, adapted) for m in b.ARMS]
        for m, layout in zip(b.ARMS, layouts, strict=True):
            self.assertEqual(sum(map(len, layout.values())), 437)
            self.assertEqual(min(map(len, layout.values())), 16)
            self.assertEqual(
                [k for k, seq in layout.items() if len(seq) == 33], list(b.PAIRS[m])
            )
            self.assertEqual(
                {k: layout[k] for k in b.SITES}, {k: layouts[0][k] for k in b.SITES}
            )
        for bad in ([], [0, 0], [20], [1, 2, 3, 4]):
            self.assertRaises(
                ValueError, b.layout, "early", {**removed, "2": bad}, adapted
            )

    def test_protocol(self):
        items = [p.job(), t.job()]
        self.assertIn(p.READY, items[1].requires)
        for mode in t.MODES:
            group = list(t.jobs(mode))
            self.assertEqual(len(group), 4)
            for job in group:
                self.assertIn(b.READY, job.requires)
                self.assertIn(b.f.TEST, job.requires)
            self.assertTrue(all(x.marker in group[-1].requires for x in group[:-1]))
            items.extend(group)
            items.extend(t.previous.jobs(mode))
        self.assertEqual(len(items), len({x.key for x in items}))
        self.assertEqual(len(items), len({x.marker for x in items}))

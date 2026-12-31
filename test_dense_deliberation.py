"""Offline checks for direct parameter writes and scoring."""

import unittest
from importlib.util import find_spec

import dense_deliberation_report as report
from test_dense_month_map import dataset

t, q, f, p = report.t, report.q, report.f, report.probe


def replies(cases):
    return [[f"{v['gold']} {v['card']} {v['value'] / 10:.1f}", 10, True] for v in cases]


class Deliberation(unittest.TestCase):
    def test_observed_labels(self):
        tasks = list(q.cold.cases())[:160]
        short, long = replies(tasks), replies(tasks)
        short[0][0] = short[0][0].replace("NO", "YES")
        outputs = {"24": {"rows": short}, "768": {"rows": long}}
        classes = f.targets(tasks, outputs)
        self.assertNotEqual(classes[f.LONG], classes[f.SHORT])
        self.assertEqual(classes, f.targets(tasks, outputs))
        self.assertNotEqual(classes[f.LONG], classes[f.SHUFFLE])
        for i in range(8):
            for j in range(2):
                ix = slice(i * 20 + j, (i + 1) * 20, 2)
                self.assertCountEqual(classes[f.LONG][ix], classes[f.SHUFFLE][ix])
        short[0] = ["YES 000 1.0", 8, True]
        with self.assertRaises(ValueError):
            f.targets(tasks, outputs)

    def test_inspections(self):
        cases = list(q.cold.cases())
        ids = [
            [
                1,
                17,
                v["identity"],
                int(v["above"]),
                v["side"] + 5,
                *divmod(v["value"], 10),
                34,
                35,
                6566,
                1058,
            ]
            for v in cases
        ]
        q.cold.check(ids)
        ids[0][2] = 80
        with self.assertRaises(ValueError):
            q.cold.check(ids)
        records = replies(cases)
        self.assertEqual(list(map(len, q.cold.assess(records, 24))), [240, 240, 60])
        records[0] = ["NO 000 9.2", 9, True]
        self.assertEqual(list(map(len, q.cold.assess(records, 24))), [239, 239, 59])
        with self.assertRaises(ValueError):
            q.cold.assess(records[:-1], 24)
        with self.assertRaises(ValueError):
            q.validate([["", 23, False]], 24)

    def test_teacher_budget(self):
        tasks = dataset()[-384:]
        data = replies(tasks)
        reference = t.month.summarize(tasks, data)
        self.assertEqual(list(map(len, reference)), [384, 384, 192, 48])
        data[0][1] = 128
        self.assertEqual(q.month_score(tasks, data, 768), reference)
        with self.assertRaises(ValueError):
            q.month_score(tasks, data, 24)
        data[0] = ["", 768, False]
        self.assertEqual(
            list(map(len, q.month_score(tasks, data, 768))), [383, 383, 191, 47]
        )

    def test_verdict_suffix(self):
        self.assertEqual(
            p.target({"gold": "YES", "card": "123", "value": 45}),
            [57445, 1032, 1049, 1050, 1051, 1032, 1052, 1046, 1053, 2],
        )
        inputs = [([1, 2], p.YES)] * (2 * p.N + p.H)
        scores = [[2, 3, [1, 0]] for _ in inputs]
        scores[0] = [2, p.YES, [1, 0]]
        scores[1] = [2, p.NO, [0, 1]]
        scores[2] = [2, p.NO, [1, 1]]
        binary, valid, correct = p.parse(inputs, scores)["fit"]
        self.assertEqual((len(binary), len(valid), len(correct)), (158, 3, 1))
        self.assertEqual(
            report.compare({1, 2, 3}, {1, 2, 4}, {2, 3, 4}), (3, 2, 1, 1, 1)
        )
        scores[0][0] += 1
        with self.assertRaises(ValueError):
            p.parse(inputs, scores)

    def test_dependencies(self):
        jobs = [
            *f.d.jobs(),
            *f.jobs(),
            *t.jobs(t.BOUND),
            *p.jobs(),
            q.job(),
            *t.jobs(t.TRANSFER),
        ]
        self.assertEqual(len({v.key for v in jobs}), len(jobs))
        self.assertEqual(len({v.marker for v in jobs}), len(jobs))
        for v in t.jobs(t.TRANSFER):
            self.assertIn(v.marker.parent.parent / t.BOUND / v.marker.name, v.requires)
        for k in f.d.FILES:
            with self.assertRaises(ValueError):
                f.path(k, f.RESET)
            with self.assertRaises(ValueError):
                t.marker(k, f.BASE, "unknown")


@unittest.skipUnless(find_spec("numpy"), "CPU study image supplies NumPy")
class Directions(unittest.TestCase):
    def test_protected_normalization(self):
        import numpy as np

        rng = np.random.default_rng(41)
        x = rng.normal(size=(256, 367))
        s = np.linspace(0.5, 2, 256)
        y = np.zeros(256)
        labels = {key: rng.choice([-1, 1], size=160) for key in f.FIXED}
        out = f.regress(x, s, y, labels)
        for k, w in out.items():
            self.assertLess(abs(x[160:] @ w).max(), 1e-8)
            self.assertGreater(np.mean((x[:160] @ w / s[:160]) * labels[k] > 0), 0.98)
        with self.assertRaises(ValueError):
            f.regress(x, s * 0, y, labels)

    def test_write_scaling(self):
        import numpy as np

        rng = np.random.default_rng(42)
        second = np.eye(7, 4)
        head = np.array([1.0, -2, 3, 0, 5, 3, 4])
        folded, free = f.directions(head, second)
        self.assertGreater(np.linalg.norm(second @ folded), np.linalg.norm(free))
        with self.assertRaises(ValueError):
            f.directions(head, np.zeros_like(second))
        first = rng.normal(size=(4, 20)).astype("<f2").astype(float)
        w = {k: rng.normal(size=20) for k in f.FIXED}
        for arm in f.CHANGED:
            a, z = f.update(first, second, w, folded, free, arm)
            delta = 8 / len(a) * z.astype(float) @ a.astype(float) - 2 * second @ first
            if arm == f.PAD:
                np.testing.assert_array_equal(delta, 0)
            else:
                np.testing.assert_allclose(
                    head @ delta, w[f.LONG if arm == f.FREE else arm], atol=0.012
                )
        with self.assertRaises(ValueError):
            f.update(first, second, w, folded, free, f.BASE)

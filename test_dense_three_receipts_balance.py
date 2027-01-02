import unittest

import dense_three_receipts_balance_report as report
import dense_three_receipts_step as step

b, probe, fit, p, t = report.b, report.probe, report.fit, report.p, report.t
replay = report.replay


class BalanceTests(unittest.TestCase):
    def test_token_schedule(self):
        self.assertEqual(step.SIZE, 541008)
        self.assertEqual(step.COUNT, 135248)
        self.assertEqual(step.parents(step.FIRST), (fit.KEEP, b.LATE))
        self.assertEqual(step.parents(step.NEXT), (b.LATE, fit.KEEP))
        self.assertEqual(step.parents(step.PLACEBO), (fit.SHAM, b.LATE))
        self.assertEqual(step.head(t.RESTORE), step.head(step.BASE))
        self.assertEqual(len(list(step.jobs())), 12)
        self.assertIs(step.stage(b.REPEAT).trace.b.native, step.native)
        self.assertEqual(step.stage(b.REPEAT).SAMPLE, 8)
        program = step.program(b.n.runner.TOOLS)
        self.assertIn("carry==0 && layer==9", program)
        self.assertEqual(program.count("keys.swap(later)"), 1)
        self.assertIn("later.push_back(project(v,2))", program)
        self.assertIn("i<vocab", program)
        step.validate([1, 2], [1, 3], [1, 3])
        step.validate([1, 2], [2, 3], [1, 4])
        with self.assertRaises(ValueError):
            step.validate([1, 2], [2, 3], [2, 3])
        with self.assertRaises(ValueError):
            step.validate([1, 2], [1, 3], [1, 2])

    def test_destinations_require_exact_stop_and_unique_initial_digit(self):
        rows = [
            v._replace(target=t)
            for v, t in zip(
                p.panel(p.TEST[0])[:6],
                ("123", "456", "731", "732", "247", "598"),
                strict=True,
            )
        ]
        out = [
            (text, 1, stop)
            for text, stop in [
                (" 123 ", True),
                ("123", True),
                ("731", False),
                ("739", True),
                ("247", False),
                ("555", True),
            ]
        ]
        self.assertEqual(report.destinations(rows, out), (1, 1, 4, 4, 3, 2))
        with self.assertRaises(ValueError):
            report.destinations(rows, out[:-1])
        with self.assertRaises(ValueError):
            report.destinations(rows[1:] + rows[:1], out)

    def test_common_requires_each_side_in_all_phrasings(self):
        def scores(good):
            return ({(report.q.ROUTE, i, j): ("", True) for i, j in good},)

        data = {
            "a": scores([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]),
            "b": scores([(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]),
            "c": scores([(0, 0), (0, 1), (1, 1), (2, 1)]),
        }
        self.assertEqual(
            report.common(data, ("a", "b")), ({(0, 0), (0, 1), (1, 0), (2, 0)}, {0})
        )
        self.assertEqual(report.common(data, tuple(data)), ({(0, 0), (0, 1)}, {0}))
        with self.assertRaises(KeyError):
            report.common(data, ("a", "d"))

    def test_partitions(self):
        base = fit.base
        for m, size in [(base, 128), (p, 384)]:
            self.assertTrue(m.validate())
            self.assertEqual(len(set(m.prompts())), size)
            for form in m.TEST:
                for i, v in enumerate(m.panel(form)):
                    self.assertEqual(v.prompt[1].count(v.target), 1)
                    self.assertEqual(v.prompt[1].count(m.panel(form)[i ^ 1].target), 1)
                    self.assertNotEqual(v.target, m.panel(form)[i ^ 1].target)
        self.assertFalse({v[2] for v in base.problems()} & {v[2] for v in p.problems()})
        self.assertFalse(
            {v.target for v in base.panel(base.TEST[0])}
            & {v.target for v in p.panel(p.TEST[0])}
        )
        self.assertEqual(p.study().TEST, p.TEST)
        self.assertNotEqual(p.DONE, base.DONE)
        self.assertNotEqual(p.DONE, fit.pos.p.DONE)
        with self.assertRaises(ValueError):
            b.p.source("invalid")

    def test_capture_default(self):
        from unittest.mock import patch

        m = fit.base
        with (
            patch.object(b.n.STORE, "load", side_effect=LookupError) as load,
            patch.object(m, "config", return_value={}),
            self.assertRaises(LookupError),
        ):
            m.checked()
        load.assert_called_once_with(m.DONE, {})

    def test_projection(self):
        import numpy as np

        rng = np.random.default_rng(2027)
        w = rng.normal(size=(6, 17))
        signal = rng.normal(size=(5, 17))
        offset = rng.normal(size=(4, 17))
        delta = fit.correction(w, offset, signal)
        np.testing.assert_allclose((w + delta) @ offset.T, 0, atol=1e-10)
        np.testing.assert_allclose(delta @ signal.T, 0, atol=1e-10)
        # Rotation within the protected directions cannot change the edit.
        np.testing.assert_allclose(
            delta, fit.correction(w, offset, signal[::-1] * 2), atol=1e-10
        )
        self.assertGreater(
            np.linalg.norm(delta), np.linalg.norm(fit.correction(w, offset))
        )
        with self.assertRaises(ValueError):
            fit.correction(w, signal, signal)
        with self.assertRaises(ValueError):
            fit.correction(w, np.zeros((3, 12)))
        with self.assertRaises(ValueError):
            fit.correction(w, np.zeros((3, 17)))

    def test_decomposition(self):
        import torch

        g = torch.tensor(
            [[2.0, 4.0, 7.0], [2.0, 1.0, 9.0], [2.0, 1.0, 4.0], [2.0, 4.0, 1.0]]
        )
        sites = torch.tensor([[2, 1], [1, 2], [1, 2], [2, 1]])
        a, d = probe.values(g, sites)
        self.assertEqual(a.tolist(), [-5.5, 0.0])
        self.assertEqual(d.tolist(), [-2.5, -3.0])
        with self.assertRaises(ValueError):
            probe.values(g, sites[[1, 1, 2, 3]])

    def test_contrast_order(self):
        import numpy as np

        m = fit.base
        x = np.zeros((len(m.TEST) * 2 * m.SIZE, 2, 3, b.n.D))
        x[:, 0] = 2
        x[2 * m.SIZE, 0] += 1
        shared, signal = fit.contrasts(x, m)
        self.assertEqual(len(shared), 4)
        self.assertEqual(signal[0, 0, 0, 0], 0.5)
        self.assertEqual(shared[1, 0, 0, 0], 2.5)
        x[0, 0] += 1
        with self.assertRaises(ValueError):
            fit.contrasts(x, m)

    def test_decode(self):
        self.assertEqual(b.head(t.RESTORE), b.head(b.LATE))
        self.assertEqual(b.head(b.OTHER), b.r.head(b.r.fit.OTHER))
        self.assertEqual(len(list(b.jobs())), 20)
        self.assertEqual(b.stage(b.REPEAT).arms(t.CPU), b.PREVIEW)
        self.assertFalse(b.stage(b.MIXED).arms(t.CPU))
        self.assertEqual(len(b.stage(b.REPEAT).cases(t.CPU, p.TEST[-1])), 48)
        self.assertNotIn(b.OTHER, b.stage(b.MIXED).arms(t.GPU))
        self.assertIn(probe.DONE, list(report.milestones()))
        self.assertEqual(fit.SIZE, 360720)
        self.assertEqual(fit.COUNT, 90176)
        self.assertEqual(probe.job().command[-1], "--receipt-inspect")

    def test_replay(self):
        spec = replay.fit
        src = spec.program(b.n.runner.TOOLS)
        self.assertIn("ids.insert(ids.end(),original.begin(),original.end());", src)
        self.assertIn("control==4?bytes:0", src)
        self.assertIn("probe.begin(ids);", src)
        self.assertLess(src.index("probe.begin(ids);"), src.index("ids.insert("))
        self.assertIn("i<vocab", src)
        self.assertEqual(spec.head(t.RESTORE), spec.head(fit.KEEP))
        self.assertEqual(len(list(replay.jobs())), 16)
        self.assertEqual(len(replay.stage(b.REPEAT).cases(t.CPU, p.TEST[-1])), 16)
        for a in (spec.FIRST, spec.LAST):
            self.assertEqual(spec.parent(a), fit.KEEP)
        for a in (spec.PLAIN_FIRST, spec.PLAIN_LAST):
            self.assertEqual(spec.parent(a), b.LATE)
        self.assertEqual(spec.FLAGS[spec.FIRST], 3)
        self.assertEqual(spec.FLAGS[spec.LAST], 4)
        with self.assertRaises(ValueError):
            spec.parent("unknown")

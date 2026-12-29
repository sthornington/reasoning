import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rule_station_cue as cue
import rule_station_report as rpt
import rule_stride as s
import rule_stride_report as report


class SmallerChanges(unittest.TestCase):
    def test_signed_changes_and_rounding(self):
        import numpy as np

        rng = np.random.default_rng(918)
        b = np.eye(2, dtype="f2") * 0.5
        a = rng.standard_normal((2, 8)).astype("f2") * 0.01
        d = a.copy()
        d[1, 1] += 1
        with patch.object(s.p.c, "RANK", 1):
            for scale in (-0.125, 0.125, 0.25, 0.5):
                change, (norm, err) = s.interpolate(a, d, b, scale)
                self.assertLess(err, 0.01)
                self.assertAlmostEqual(norm, abs(scale), delta=0.001)
                self.assertAlmostEqual(
                    float(change[1, 1] - a[1, 1]), scale, delta=0.001
                )
                self.assertTrue(np.array_equal(a[0], change[0]))
            self.assertRaises(ValueError, s.interpolate, a, a, b, 0.125)
            d[0, 2] = 3
            self.assertRaises(ValueError, s.interpolate, a, d, b, 0.125)

    def test_scale_guards(self):
        files = {
            k: {
                "sha256": k,
                "bytes": 100,
                "changes": [[i, abs(scale), 0] for i in s.SITES],
            }
            for k, (_, scale) in s.SCALES.items()
        }
        s.validate(files, 100)
        self.assertRaises(ValueError, s.validate, files, 101)
        files[s.ARMS[0]]["changes"][2][2] = 0.05
        self.assertRaises(ValueError, s.validate, files, 100)

    def test_cpu_aggregation(self):
        a = [[i, 1.0, 2.0, 0.2] for i in range(16)]
        b = [[i, 1.0, 1.0, 0.1 if i < 6 else 0.2 if i < 13 else 0.3] for i in range(16)]
        for data in (a, b):
            s.cpu.validate("shield", data)
        self.assertEqual(
            report.compare(a, b), [384, 16, "0.181250", "+0.018750", 6, 3, 7]
        )
        self.assertRaises(ValueError, s.cpu.validate, "shield", a[:-1])
        a[8][2] = 25.0
        self.assertRaises(ValueError, s.cpu.validate, "shield", a)

    def test_independent_dependencies(self):
        import rule_anchor_trial as t

        self.assertEqual(t.family(s.ARMS[0]), (s, t.STRIDE_RESET))
        self.assertEqual(len(list(t.deployments(s, t.STRIDE_RESET))), 11)
        self.assertTrue(
            all(
                t.marker("shield", "locked") in t.job(k, "locked").requires
                for k in s.ARMS
            )
        )


class Weather(unittest.TestCase):
    def test_first_failure(self):
        book = cue.s.d.book(898)
        q = next(q for q in cue.s.d.panel(book) if q["need"] == "both")
        answer = cue.s.e.target(q, book.catalog)
        amount = book.catalog[q["month"]]["magnitude"]
        correct = f"{answer} {q['card']} {amount}"
        calls = [["facts", q["name"], 5], ["web", q["month"], 6]]
        for control, expected in (
            ([["answer", correct, 4]], "early"),
            ([calls[1]], "tool"),
            ([["facts", "wrong", 5]], "key"),
            (calls + [calls[0]], "extra"),
            (calls + [["cutoff", "", 24]], "cutoff"),
            (calls + [["invalid", "", 6]], "invalid"),
            (calls + [["answer", correct, 5]], "correct"),
            (calls + [["answer", f"{answer} wrong {amount}", 6]], "citation"),
            (calls + [["answer", f"wrong {q['card']} {amount}", 7]], "verdict"),
            (calls + [["answer", "wrong wrong 0", 3]], "both"),
        ):
            self.assertEqual(rpt.first_error(q, control, book.catalog), expected)

    def test_guidance_is_crossed(self):
        with (
            patch.object(cue.s.e, "guidance", return_value="advice"),
            patch.object(
                cue.s.e,
                "Student",
                side_effect=lambda c, m, n: SimpleNamespace(
                    advice="advice" if m == "deliberating" else "", mode=m
                ),
            ),
        ):
            for k, m in cue.MODES.items():
                v = cue.engine(None, m, 1, k)
                self.assertEqual(
                    (m, v.advice), (v.mode, "advice" if k == cue.ADDED else "")
                )
                for name in cue.ROLES[k]:
                    self.assertEqual(
                        cue.job(name, k).requires,
                        tuple(cue.s.marker(name, z) for z in cue.s.MODES),
                    )
            self.assertRaises(ValueError, cue.engine, None, "direct", 1, cue.REMOVED)
        self.assertRaises(ValueError, cue.marker, "teacher", cue.ADDED)

    def test_paired_budget_table(self):
        a = {"model": {"task": (9, {0, 2, 3})}}
        b = {"model": {"task": (9, {1, 2})}}
        self.assertEqual(
            rpt.budget_comparison(a, b), ["| model | task | 9 | 1 | 2 | 1 | 5 |"]
        )

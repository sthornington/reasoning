"""Controls on the transfer of gate edits to complete answers."""

import unittest
from unittest.mock import patch

import dense_gate_decision as d
import dense_gate_report as report


class Decisions(unittest.TestCase):
    def test_rows(self):
        for arm, rows in d.CASES.items():
            self.assertEqual(sorted(set(rows)), list(rows))
            if arm not in (d.BASE, "spare2"):
                self.assertEqual(d.origin.CASES[arm], (rows, -1))
        self.assertEqual(set(d.CASES["rest"]) ^ set(d.CASES["spare2"]), {0, 2})
        self.assertEqual(len(d.CASES["rest"]), len(d.CASES["spare2"]))
        self.assertEqual(d.CASES[d.BASE], d.CASES[d.RESET])
        with self.assertRaises(ValueError):
            d.marker("after", d.t.BOUND)

    def test_equivalent_controls(self):
        jobs = list(d.jobs())
        pending = {j.marker for j in jobs}
        self.assertEqual(len(pending), 19)
        for j in jobs:
            self.assertTrue(pending.isdisjoint(j.requires))
            pending.remove(j.marker)
        by_marker = {j.marker: set(j.requires) for j in jobs}
        for panel in d.t.PANELS:
            for arm in d.CASES:
                job = d.marker(arm, panel)
                self.assertIn(d.prior.marker(d.WIDE, panel), by_marker[job])
                if arm != d.RESET:
                    self.assertIn(job, by_marker[d.marker(d.RESET, panel)])
                if arm != d.BASE:
                    self.assertIn(d.marker(d.BASE, panel), by_marker[job])
                if panel == d.t.TRANSFER:
                    self.assertIn(d.marker(arm, d.t.BOUND), by_marker[job])

    def test_native_verification(self):
        with patch.object(d.e, "CPP") as fake:
            fake.read_text.return_value = """
    require(argc==3,"Expected model and adapter");
    auto cp=llama_context_default_params();
    llama_batch_ext_free(batch);
"""
            generated = d.source()
            self.assertEqual(generated.count("actual==expected"), 2)
            self.assertLess(
                generated.index("actual==original"),
                generated.index("llama_batch_ext_free"),
            )
            self.assertIn("std::fill_n(start,stride,0)", generated)
            fake.read_text.return_value *= 2
            with self.assertRaises(ValueError):
                d.source()

    def test_difference(self):
        self.assertEqual(
            report.interaction({d.BASE: 467, "row": 50, "rest": 486, "whole": 252}),
            (-417, -234, 183),
        )
        self.assertEqual(
            report.interaction({d.BASE: 30, "row": 12, "rest": 21, "whole": 3}),
            (-18, -18, 0),
        )


class SingleActivation(unittest.TestCase):
    def test_shared_controls_and_reverse_dependencies(self):
        import dense_scalar as s

        jobs = list(s.jobs())
        pending = {j.marker for j in jobs}
        self.assertEqual(len(pending), 17)
        for j in jobs:
            self.assertTrue(pending.isdisjoint(j.requires))
            pending.remove(j.marker)
        by_marker = {j.marker: set(j.requires) for j in jobs}
        for panel in d.t.PANELS:
            for arm in s.CASES:
                job = s.marker(arm, panel)
                self.assertIn(d.marker(d.RESET, panel), by_marker[job])
                if arm != s.RESET:
                    self.assertIn(job, by_marker[s.marker(s.RESET, panel)])
                if panel == d.t.TRANSFER:
                    self.assertIn(s.marker(arm, d.t.BOUND), by_marker[job])

    def test_position_and_weight_controls(self):
        import dense_scalar as s

        self.assertEqual(s.CASES[s.BASE], s.CASES[s.RESET])
        self.assertEqual(s.CASES["erase"], (4, ()))
        for arm in ("row", "first", "second", "twice", "live"):
            self.assertEqual(s.CASES[arm][1], (0,))
        self.assertIn("s.mode==3?8448:0", s.TAP)
        self.assertIn("s.mode==5?twin", s.TAP)
        self.assertIn("s.mode==6?2:1", s.TAP)
        self.assertIn("get(8352)==twin", s.TAP)
        self.assertIn("runner.add(0,0,1,true)", s.INIT)
        self.assertIn("s.constant==twin", s.TAP)
        self.assertEqual(s.TAP.count("ggml_backend_tensor_set("), 1)

    def test_returned_counts(self):
        import dense_scalar as s

        with (
            patch.object(
                report.audit,
                "teachers",
                return_value={24: {"comparisons": ({0, 1, 2}, {0})}},
            ),
            patch.object(report.audit.ref, "expense", return_value=[]),
            patch.object(s, "marker") as marker,
            patch.object(s, "checked") as checked,
            patch.dict(s.CASES, {s.BASE: (0, ()), "first": (2, (0,))}, clear=True),
        ):
            marker.return_value.is_file.return_value = True

            def sample(arm, panel):
                ok = arm == s.BASE
                replies = [["YES" if ok else "", 1 if ok else 24, ok]]
                scores = {
                    "solved": {1, 2} if ok else {0, 1},
                    "groups": set(),
                    "grounded": {1} if ok else set(),
                }
                return (
                    {},
                    {"trials": {s.t.FIRST: {"rows": replies}}},
                    {"boundary": scores},
                )

            checked.side_effect = sample
            result = report.panel(s.t.BOUND, s)
            self.assertIn("| comparisons | first | 2 | 1 | 1 | 0 | 0 | 0 |", result)
            self.assertIn("| first | 1 | 1 | 0 |", result)

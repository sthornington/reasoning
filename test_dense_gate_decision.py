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

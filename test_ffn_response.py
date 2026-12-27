"""Counterfactual channel selection and storage checks."""

import math
import unittest
from unittest.mock import patch

import bit_deploy as d
import ffn_order_report as report
import ffn_response as r

try:
    import torch
except ImportError:
    torch = None


class ChannelResponses(unittest.TestCase):
    def data(self):
        return {
            k: [[1 + j, 1 + int(j != i % 5)] for i in range(r.o.N)]
            for j, k in enumerate(r.CANDIDATES)
        }

    def test_discovery_and_control(self):
        data = self.data()
        choices = r.selection(data)
        self.assertEqual(choices["level"], [r.BASE] * r.o.N)
        self.assertEqual(
            choices["contrast"], [r.CANDIDATES[i % 5] for i in range(r.o.N)]
        )
        self.assertNotEqual(choices["contrast"], choices["placebo"])
        self.assertCountEqual(choices["contrast"], choices["placebo"])
        self.assertEqual(choices, r.selection(data))
        data[r.BASE][0][1] = math.nan
        with self.assertRaises(ValueError):
            r.selection(data)
        data.pop(r.BASE)
        with self.assertRaises(ValueError):
            r.selection(data)

    @unittest.skipIf(torch is None, "Run with offline Torch")
    def test_centers_each_group_and_uses_cross_terms(self):
        inputs = torch.tensor([[10, 12], [11, 11], [12, 10], [0, 0], [2, -2], [4, -4]])
        weight = torch.tensor([[1, 1]])
        raw, delta = r.discrepancy(inputs, weight)
        self.assertEqual(raw, 242)
        self.assertEqual(delta, 0)
        flipped = torch.tensor([[1, -1]])
        self.assertGreater(r.discrepancy(inputs, flipped)[1], 0)
        with self.assertRaises(ValueError):
            r.discrepancy(inputs[:-1], weight)

    def test_replication_report(self):
        fake = {"right": [True, False, False] * 60, "margin": 0.1, "logp": -4.2}
        data = self.data()
        record = {
            "choices": r.selection(data),
            "errors": {"replication": data},
            "measured": {k: {"replication": fake} for k in (r.BASE, *r.FITS)},
        }
        with (
            patch.object(r, "MARKER") as marker,
            patch.object(r, "read", return_value=record),
            patch.object(r, "verified", return_value=record),
        ):
            marker.is_file.return_value = True
            lines = report.response()
            self.assertTrue(
                any("Changed premise | 6 | 5 | 5 | 5 | 5" in s for s in lines)
            )
            self.assertTrue(any("60 | 60 | 0 | 0 | 0 |" in s for s in lines))

    def test_selected_files_require_completed_map(self):
        tests = {j.key: j for j in d.jobs()}
        for arm, name in d.SELECTED.items():
            self.assertIn(r.MARKER, tests["precision-direct-" + arm].requires)
            self.assertEqual(d.fmt(arm), r.path(name).stem)
        self.assertIn(r.o.job().marker, r.job().requires)
